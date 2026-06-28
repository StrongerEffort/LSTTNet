import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
from util import box_ops
from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized)
from function import normal,normal_style
from function import calc_mean_std, calc_sda_loss
import scipy.stats as stats
from models.ViT_helper import DropPath, to_2tuple, trunc_normal_
from lpips import LPIPS
from util.style_loss import calc_gram_matrix
from models.sft import SFTLayer

class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=512, patch_size=8, in_chans=3, embed_dim=512):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.up1 = nn.Upsample(scale_factor=2, mode='nearest')

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)
    
        return x


decoder = nn.Sequential(
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 256, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2, mode='nearest'),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 128, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2, mode='nearest'),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 128, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 64, (3, 3)),
    nn.ReLU(),
    nn.Upsample(scale_factor=2, mode='nearest'),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 3, (3, 3)),
)

vgg = nn.Sequential(
    nn.Conv2d(3, 3, (1, 1)),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(3, 64, (3, 3)),
    nn.ReLU(),  # relu1-1
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 64, (3, 3)),
    nn.ReLU(),  # relu1-2
    nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(64, 128, (3, 3)),
    nn.ReLU(),  # relu2-1
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 128, (3, 3)),
    nn.ReLU(),  # relu2-2
    nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(128, 256, (3, 3)),
    nn.ReLU(),  # relu3-1
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),  # relu3-2
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),  # relu3-3
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 256, (3, 3)),
    nn.ReLU(),  # relu3-4
    nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(256, 512, (3, 3)),
    nn.ReLU(),  # relu4-1, this is the last layer used
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),  # relu4-2
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),  # relu4-3
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),  # relu4-4
    nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),  # relu5-1
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),  # relu5-2
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU(),  # relu5-3
    nn.ReflectionPad2d((1, 1, 1, 1)),
    nn.Conv2d(512, 512, (3, 3)),
    nn.ReLU()  # relu5-4
)

class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

class StyTrans(nn.Module):
    """ This is the style transform transformer module """
    
    def __init__(self,encoder,decoder,PatchEmbed, transformer,args):

        super().__init__()
        enc_layers = list(encoder.children())
        self.enc_1 = nn.Sequential(*enc_layers[:4])  # input -> relu1_1
        self.enc_2 = nn.Sequential(*enc_layers[4:11])  # relu1_1 -> relu2_1
        self.enc_3 = nn.Sequential(*enc_layers[11:18])  # relu2_1 -> relu3_1
        self.enc_4 = nn.Sequential(*enc_layers[18:31])  # relu3_1 -> relu4_1
        self.enc_5 = nn.Sequential(*enc_layers[31:44])  # relu4_1 -> relu5_1
        
        for name in ['enc_1', 'enc_2', 'enc_3', 'enc_4', 'enc_5']:
            for param in getattr(self, name).parameters():
                param.requires_grad = False

        self.mse_loss = nn.MSELoss()
        self.transformer = transformer
        hidden_dim = transformer.d_model       
        self.decode = decoder
        self.embedding = PatchEmbed
        self.use_lpips = True
        self.lpips_fn = LPIPS(net='alex').to('cuda')
        self.sft1 = SFTLayer(content_channels=512, style_channels=512)  # 示例通道数



    def encode_with_intermediate(self, input):
        results = [input]
        for i in range(5):
            func = getattr(self, 'enc_{:d}'.format(i + 1))
            results.append(func(results[-1]))
        return results[1:]

    def calc_content_loss(self, input, target):
      assert (input.size() == target.size())
      assert (target.requires_grad is False)
      return self.mse_loss(input, target)

    def calc_perceptual_style_loss(self, input_feats, target_feats):
        # 简单用各层L1风格感知损失
        loss = 0.0
        for inp, tgt in zip(input_feats, target_feats):
            loss += torch.nn.functional.l1_loss(inp, tgt.detach())
        return loss / len(input_feats)
    
    def calc_enhanced_style_loss(self, input_feats, target_feats, alpha=1.0, beta=1.0, gamma=1.0, delta=0.5):
        """ 
        input_feats, target_feats: list of multi层features [relu1_1, relu2_1, relu3_1...]
        alpha: gram matrix loss权重
        beta: mean/std损失权重
        gamma: SDA损失权重
        delta: perceptual风格损失权重
        """
        loss_gram = 0.0
        loss_meanstd = 0.0
        loss_sda = 0.0

        for inp, tgt in zip(input_feats, target_feats):
            # 归一化 Gram 矩阵损失
            input_gram = calc_gram_matrix(inp)
            target_gram = calc_gram_matrix(tgt)
            loss_gram += self.mse_loss(input_gram, target_gram)

            # 均值方差损失
            input_mean, input_std = calc_mean_std(inp)
            target_mean, target_std = calc_mean_std(tgt)
            loss_meanstd += self.mse_loss(input_mean, target_mean) + self.mse_loss(input_std, target_std)

            # SDA 损失
            loss_sda += calc_sda_loss(inp, tgt)

        loss_gram /= len(input_feats)
        loss_meanstd /= len(input_feats)
        loss_sda /= len(input_feats)

        loss_perceptual = self.calc_perceptual_style_loss(input_feats, target_feats)

        return alpha * loss_gram + beta * loss_meanstd + gamma * loss_sda + delta * loss_perceptual
    
    def forward(self, samples_c: NestedTensor,samples_s: NestedTensor):
        
        lambda_c = 2.0         # 保持结构清晰2.0
        lambda_s = 3.0         # 风格更强3.0
        lambda_lpips = 0.6     # 降低感知模糊0.6
        lambda_id1 = 25.0      # 增加保真度，避免糊掉25.0
        lambda_id2 = 0.7        #0.7
 
        alpha, beta, gamma, delta = 1.0, 1.5, 2.5, 1.0 #1.0 1.5 2.5 1.0

        
        #alpha = 0.0  # mean/std 风格损失权重
        #beta = 1.0   # gram matrix 辅助风格损失权重
        #lpha, beta, gamma, delta = 0.9, 0.6, 2.5, 0.6  # 风格损失权重更平衡 
        
        content_input = samples_c
        style_input = samples_s
        if isinstance(samples_c, (list, torch.Tensor)):
            samples_c = nested_tensor_from_tensor_list(samples_c)   # support different-sized images padding is used for mask [tensor, mask] 
        if isinstance(samples_s, (list, torch.Tensor)):
            samples_s = nested_tensor_from_tensor_list(samples_s) 
        
        # ### features used to calcate loss 
        content_feats = self.encode_with_intermediate(samples_c.tensors)
        style_feats = self.encode_with_intermediate(samples_s.tensors)

        ### Linear projection
        style = self.embedding(samples_s.tensors)
        content = self.embedding(samples_c.tensors)
        
        # postional embedding is calculated in transformer.py
        pos_s = None
        pos_c = None

        mask = None
        hs = self.transformer(style, mask , content, pos_c, pos_s)

        # 提取结构引导（可以用中间层 relu4_1）
        content_guide = content_feats[-1]  # [B, 512, H/16, W/16]
        style_feat_map = hs  # 假设 shape: [B, 512, H/16, W/16]

        # 结构调制
        modulated_feat = self.sft1(style_feat_map, content_guide)
        # 对齐分辨率
        if modulated_feat.size(2) != style_feat_map.size(2) or modulated_feat.size(3) != style_feat_map.size(3):
            modulated_feat = F.interpolate(
                modulated_feat, 
                size=(style_feat_map.size(2), style_feat_map.size(3)), 
                mode='bilinear', 
                align_corners=False
            )   
        
        modulated_feat = F.layer_norm(modulated_feat, modulated_feat.shape[1:])
        style_feat_map = F.layer_norm(style_feat_map, style_feat_map.shape[1:])
            
        Ics = self.decode(style_feat_map + modulated_feat)

        Ics_feats = self.encode_with_intermediate(Ics)    

        loss_c = self.calc_content_loss(normal(Ics_feats[-1]), normal(content_feats[-1]))+self.calc_content_loss(normal(Ics_feats[-2]), normal(content_feats[-2]))
        # Style loss
        # Style loss

        
        
        # 在forward里
        selected_layers = [0, 1, 2, 3, 4]
        input_feats = [Ics_feats[i] for i in selected_layers]
        target_feats = [style_feats[i].detach() for i in selected_layers]

        loss_s = self.calc_enhanced_style_loss(input_feats, target_feats, alpha, beta, gamma, delta)


        # LPIPS (vs style)
        if self.use_lpips and lambda_lpips > 0:
            Ics_norm = 2 * Ics.clamp(0, 1) - 1
            style_norm = 2 * samples_s.tensors.clamp(0, 1) - 1
            loss_lpips = self.lpips_fn(Ics_norm, style_norm).mean()
        else:
            loss_lpips = torch.tensor(0.0, device=Ics.device)
            
        
        Icc = self.decode(self.transformer(content, mask , content, pos_c, pos_c))
        Iss = self.decode(self.transformer(style, mask , style, pos_s, pos_s))    

        #Identity losses lambda 1    
        loss_lambda1 = self.calc_content_loss(Icc,content_input)+self.calc_content_loss(Iss,style_input)
        
        #Identity losses lambda 2
        Icc_feats=self.encode_with_intermediate(Icc)
        Iss_feats=self.encode_with_intermediate(Iss)
        loss_lambda2 = self.calc_content_loss(Icc_feats[0], content_feats[0])+self.calc_content_loss(Iss_feats[0], style_feats[0])
        for i in range(1, 5):
            loss_lambda2 += self.calc_content_loss(Icc_feats[i], content_feats[i])+self.calc_content_loss(Iss_feats[i], style_feats[i])
        # Please select and comment out one of the following two sentences
         # Static loss weights

        #total_loss = lambda_c * loss_c + lambda_s * loss_s + lambda_id1 * loss_lambda1 + lambda_id2 * loss_lambda
        total_loss = lambda_c * loss_c + lambda_s * loss_s + lambda_lpips * loss_lpips + lambda_id1 * loss_lambda1 + lambda_id2 * loss_lambda2
        if self.training:
            return Ics, total_loss, loss_c, loss_s, loss_lambda1, loss_lambda2   #train
        else:
            return Ics    #test   