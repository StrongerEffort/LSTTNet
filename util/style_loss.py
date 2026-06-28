import torch
def calc_gram_matrix(feat):
    # 减去均值归一化后计算 Gram Matrix
    B, C, H, W = feat.size()
    feat_reshaped = feat.view(B, C, -1)
    feat_mean = feat_reshaped.mean(dim=2, keepdim=True)
    feat_norm = feat_reshaped - feat_mean
    gram = torch.bmm(feat_norm, feat_norm.transpose(1, 2)) / (C * H * W)
    return gram
