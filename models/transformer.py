import copy
from typing import Optional, List
import torch
import torch.nn.functional as F
from torch import nn, Tensor
from function import normal,normal_style
import numpy as np
import os
from scipy.ndimage import distance_transform_edt
from typing import Optional, Tuple

from models.fdr_content import StageThreeFusionUnit
from models.fse_style import StageThreeFusionUnit_Style


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"

class Transformer(nn.Module):

    def __init__(self, d_model=512, nhead=8, num_encoder_layers=3,
                 num_decoder_layers=3, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False,
                 return_intermediate_dec=False):
        super().__init__()

        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder_c = TransformerEncoder_Content(encoder_layer, num_encoder_layers, d_model, encoder_norm, )
        self.encoder_s = TransformerEncoder_Style(encoder_layer, num_encoder_layers, d_model, encoder_norm, )

        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                          return_intermediate=return_intermediate_dec)

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead

        self.new_ps = nn.Conv2d(512 , 512 , (1,1))
        self.averagepooling = nn.AdaptiveAvgPool2d(18)

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, style, mask , content, pos_embed_c, pos_embed_s):

        # content-aware positional embedding
        content_pool = self.averagepooling(content)       
        pos_c = self.new_ps(content_pool)
        pos_embed_c = F.interpolate(pos_c, mode='bilinear',size= style.shape[-2:])

        ###flatten NxCxHxW to HWxNxC     
        style = style.flatten(2).permute(2, 0, 1)
        if pos_embed_s is not None:
            pos_embed_s = pos_embed_s.flatten(2).permute(2, 0, 1)
      
        content = content.flatten(2).permute(2, 0, 1)
        if pos_embed_c is not None:
            pos_embed_c = pos_embed_c.flatten(2).permute(2, 0, 1)
     
        
        style = self.encoder_s(style, src_key_padding_mask=mask, pos=pos_embed_s)
        content = self.encoder_c(content, src_key_padding_mask=mask, pos=pos_embed_c)
        hs = self.decoder(content, style, memory_key_padding_mask=mask,
                          pos=pos_embed_s, query_pos=pos_embed_c)[0]
        
        ### HWxNxC to NxCxHxW to
        N, B, C= hs.shape          
        H = int(np.sqrt(N))
        hs = hs.permute(1, 2, 0)
        hs = hs.view(B, C, -1,H)

        return hs


class TransformerEncoder_Content(nn.Module):

    def __init__(self, encoder_layer, num_layers, d_model, norm=None,base_channel=48):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)  
        self.num_layers = num_layers
        self.norm = norm
        self.fine_guidance_conv = nn.Conv2d(513, 48, kernel_size=1)
        self.fine_guidance_norm = nn.BatchNorm2d(48) 
        self.fine_to_dmodel = nn.Conv2d(48, d_model, kernel_size=1)
        
        self.stage3_1 = StageThreeFusionUnit(input_branches=3, output_branches=3, c=base_channel, dilation=1)
        self.stage3_2 = StageThreeFusionUnit(input_branches=3, output_branches=3, c=base_channel, dilation=2)
        self.stage3_3 = StageThreeFusionUnit(input_branches=3, output_branches=3, c=base_channel, dilation=3)

        self.fusion_units = nn.ModuleList([
            self.stage3_1,  
            self.stage3_2,   
            self.stage3_3    
        ])
        self.edge_to_512 = nn.Conv2d(1, 512, 1, bias=False).cuda()             
        self.conv1x1_48_to_512 = nn.Conv2d(48, 512, kernel_size=1).cuda()
        
        self.gating_conv = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(512, 512, kernel_size=1),
            nn.Sigmoid()
        ).cuda()

        # 替换 gating_conv 部分
        self.structure_gate = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),      
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 512, 1),               
            nn.Sigmoid()                        
        ).cuda()
    
    def forward(self, src,
            mask: Optional[Tensor] = None,
            src_key_padding_mask: Optional[Tensor] = None,
            pos: Optional[Tensor] = None
            ):
        output = src
        N, B, C = output.shape
        H = W = int(N ** 0.5) 
        test_x = False
        if( N == 64 * 64):
            test_x = True
        fine_feature = None
        x2 = None
        
        
        for i, layer in enumerate(self.layers):
            output = layer(output, src_mask=mask,
                        src_key_padding_mask=src_key_padding_mask, pos=pos)
            
            output = output.permute(1, 0, 2)  
            x_4d = output.transpose(1, 2).reshape(B, C, H, W)  
            if test_x:
                x_4d = F.avg_pool2d(x_4d, kernel_size=2, stride=2)   

            x_1 = F.interpolate(x_4d, scale_factor=8, mode='bilinear', align_corners=False)
            x_1 = nn.Conv2d(C, 48, kernel_size=1).cuda()(x_1)
            
            x_2 = F.interpolate(x_4d, scale_factor=4, mode='bilinear', align_corners=False)
            x_2 = nn.Conv2d(C, 96, kernel_size=1).cuda()(x_2)
            
            x_3 = F.interpolate(x_4d, scale_factor=2, mode='bilinear', align_corners=False)
            x_3 = nn.Conv2d(C, 192, kernel_size=1).cuda()(x_3)
            
            x = x2 if x2 is not None else [x_1, x_2, x_3]
            
            fusion_input = x_1 if fine_feature is None else fine_feature
            x_fused, fine, bd = self.fusion_units[i](x, fusion_input)
            x2 = x_fused
            
            bd = F.avg_pool2d(bd, kernel_size=8, stride=8).cuda() 
            fine = F.avg_pool2d(fine, kernel_size=8, stride=8)     
            fine = self.conv1x1_48_to_512(fine)                    
            
            bd_edt = TransformerEncoder_Content.approximate_edt(bd)
            
            fine_guided = torch.cat([fine, bd_edt], dim=1)        
            fine_guided = self.fine_guidance_conv(fine_guided)
            fine_guided = self.fine_guidance_norm(fine_guided)
            fine_guided = F.relu(fine_guided)
            
            fine_feature = self.fine_to_dmodel(fine_guided)         
            x_gate = fine
            
            structure_mask = bd_edt  # [B, 1, H, W]
            

            if test_x:
                x_gate = F.interpolate(x_gate, size=(64, 64), mode='bilinear', align_corners=False)
                structure_mask = F.interpolate(structure_mask, size=(64, 64), mode='bilinear', align_corners=False)
            #print(f"fine_feature: {fine_feature.shape}")
            conv1x1 = nn.Conv2d(512, 48, kernel_size=1).cuda()
            x_reduced = conv1x1(fine_feature) 

            fine_feature = F.interpolate(x_reduced, size=(256,256), mode='bilinear', align_corners=False)
    
            structure_weight = self.structure_gate(structure_mask)  
            gate = self.gating_conv(x_gate)                   
            gated_fine = x_gate * gate * structure_weight                      
            gated_fine_flat = gated_fine.flatten(2).permute(2, 0, 1) 
            output = output.permute(1, 0, 2)  
            output = output + gated_fine_flat       
        if self.norm is not None:
            output = self.norm(output)
        
        return output

    @staticmethod
    def approximate_edt(tensor: torch.Tensor, iterations: int = 10) -> torch.Tensor:
        dist = 1.0 - tensor.clone()
        for _ in range(iterations):
            dist = F.avg_pool2d(dist, kernel_size=3, stride=1, padding=1)
        dist_min = dist.amin(dim=[1, 2, 3], keepdim=True)
        dist_max = dist.amax(dim=[1, 2, 3], keepdim=True)
        dist = (dist - dist_min) / (dist_max - dist_min + 1e-8)

        return dist

class TransformerEncoder_Style(nn.Module):
    def __init__(self, encoder_layer, num_layers, d_model, norm=None, base_channel=48):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.norm = norm
        self.num_layers = num_layers

        self.up_1 = nn.ConvTranspose2d(512, 48, kernel_size=8, stride=8)
        self.up_2 = nn.ConvTranspose2d(512, 96, kernel_size=4, stride=4)
        self.up_3 = nn.ConvTranspose2d(512, 192, kernel_size=4, stride=2, padding=1)

        self.fusion_units = nn.ModuleList([
            StageThreeFusionUnit_Style(3, 3, base_channel, 1),
            StageThreeFusionUnit_Style(3, 3, base_channel, 2),
            StageThreeFusionUnit_Style(3, 3, base_channel, 3),
        ])

        self.fine_down = nn.AvgPool2d(8)
        self.fine_up = nn.Conv2d(48, d_model, kernel_size=1)

        self.fine_guidance_conv = nn.Sequential(
            nn.Conv2d(d_model, base_channel, 1),
            nn.BatchNorm2d(base_channel),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channel, d_model, 1)
        )

    def forward(self, src, mask=None, src_key_padding_mask=None, pos=None):
        output = src
        N, B, C = output.shape
        H = W = int(N ** 0.5)

        test_x = (N == 64 * 64)

        fine_feature = None
        x3 = None

        for i, layer in enumerate(self.layers):
            output = layer(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask, pos=pos)
            x_4d = output.permute(1, 2, 0).reshape(B, C, H, W)
            x3 = x_4d
            if test_x:
                x_4d = F.avg_pool2d(x_4d, kernel_size=2, stride=2)   # → [B, 512, 32, 32]

            x_1 = self.up_1(x_4d)
            x_2 = self.up_2(x_4d)
            x_3 = self.up_3(x_4d)

            fusion_input = x_1 if fine_feature is None else fine_feature
            x_fused, _, _ = self.fusion_units[i]([x_1, x_2, x_3], fusion_input)

            fine_down = self.fine_down(x_fused[0])  
            fine_proj = self.fine_up(fine_down)     

            fine_feature = self.fine_guidance_conv(fine_proj)  # [B,512,32,32]

            x_reduced = F.conv2d(fine_feature, weight=torch.eye(48, 512).view(48, 512, 1, 1).to(fine_feature.device))  # 简单线性变换替代conv1x1
            fine_feature = F.interpolate(x_reduced, size=(256, 256), mode='bilinear', align_corners=False)

            if test_x:
                output_feat = x3  
            else:
                output_feat = x_4d

            output = output_feat.flatten(2).transpose(1, 2).permute(1, 0, 2)  # [N, B, C]

        if self.norm is not None:
            output = self.norm(output)

        return output

        
class TransformerDecoder(nn.Module):

    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        output = tgt

        intermediate = []

        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return output.unsqueeze(0)


class TransformerEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self,
                     src,
                     src_mask: Optional[Tensor] = None,
                     src_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None):
        q = k = self.with_pos_embed(src, pos)
        # q = k = src
        # print(q.size(),k.size(),src.size())
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

    def forward_pre(self, src,
                    src_mask: Optional[Tensor] = None,
                    src_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class TransformerDecoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        # d_model embedding dim
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     tgt_mask: Optional[Tensor] = None,
                     memory_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None):

       
        q = self.with_pos_embed(tgt, query_pos)
        k = self.with_pos_embed(memory, pos)
        v = memory 
 
        tgt2 = self.self_attn(q, k, v, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
    
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]

        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]

        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_transformer(args):
    return Transformer(
        d_model=args.hidden_dim,
        dropout=args.dropout,
        nhead=args.nheads,
        dim_feedforward=args.dim_feedforward,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        normalize_before=args.pre_norm,
        return_intermediate_dec=True,
    )


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
