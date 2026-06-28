import torch
import torch.nn as nn
import torch.nn.functional as F

def calc_mean_std(feat, eps=1e-5):
    # Assume input shape is (B, C, H, W)
    size = feat.size()
    assert len(size) == 4
    N, C = size[:2]
    feat_var = feat.view(N, C, -1).var(dim=2, unbiased=False) + eps
    feat_std = feat_var.sqrt().view(N, C, 1, 1)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std

class SFTLayer(nn.Module):
    """Structure-aware Feature Transform Layer"""
    def __init__(self, content_channels, style_channels):
        super(SFTLayer, self).__init__()
        self.gamma_conv = nn.Sequential(
            nn.Conv2d(content_channels, style_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.beta_conv = nn.Sequential(
            nn.Conv2d(content_channels, style_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, content_feat, style_feat):
        # 保证尺寸匹配：先 resize content_feat 到 style_feat 尺寸
        if content_feat.shape[2:] != style_feat.shape[2:]:
            content_feat = F.interpolate(content_feat, size=style_feat.shape[2:], mode='bilinear', align_corners=False)

        # 重新计算 mean/std 后再做 AdaIN
        c_mean, c_std = calc_mean_std(content_feat)
        s_mean, s_std = calc_mean_std(style_feat)

        normalized = (content_feat - c_mean) / c_std
        adaIN_feat = normalized * s_std + s_mean

        # SFT modulation
        gamma = self.gamma_conv(content_feat)
        beta = self.beta_conv(content_feat)

        return adaIN_feat * gamma + beta