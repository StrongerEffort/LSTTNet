import torch
import torch.nn as nn
import torch.nn.functional as F
import collections

from scipy.ndimage import distance_transform_edt
import numpy as np

BN_MOMENTUM = 0.1
ALIGN_CORNERS = True
      
class PseudoFlowField(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.flow_conv = nn.Conv2d(in_channels, 2, kernel_size=1)

    def forward(self, x1, x_down):
        """
        x1: [B, 48, 256, 256]
        x_down: [B, 96, 256, 256]
        return: flow_field [B, 256, 256, 2]
        """
        x = torch.cat([x1, x_down], dim=1)  # [B, 144, 256, 256]
        flow = self.flow_conv(x)            # [B, 2, 256, 256]
        flow = flow.permute(0, 2, 3, 1)     # [B, 256, 256, 2]
        return flow

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, dilation=1, multi_grid=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=dilation * multi_grid,
                               dilation=dilation * multi_grid, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out



class FusionModule(nn.Module):
    def __init__(self, basechannel, abstract_channels=None, stage=2):
        super(FusionModule, self).__init__()
        self.stage = stage

        # 边缘 + 精细内容融合
        self.edge_fusion = nn.Sequential(
            nn.Conv2d(basechannel * 2, basechannel, kernel_size=1, bias=False),
            nn.InstanceNorm2d(basechannel),
            nn.ReLU(inplace=True)
        )
        self.edge_out = nn.Conv2d(basechannel, 1, kernel_size=1, bias=False)

        # 注意：风格部分被去除，不再使用 style_fusion

        # 中间语义融合（只与 seg_body、edge_feat 相关）
        if stage == 2:
            in_ch = basechannel  # seg_body only
        else:
            in_ch = basechannel + basechannel  # seg_body + edge_feat

        self.seg_mid_fusion = nn.Sequential(
            nn.Conv2d(in_ch, basechannel, kernel_size=1, bias=False),
            nn.InstanceNorm2d(basechannel),
            nn.ReLU(inplace=True)
        )
        self.seg_mid_out = nn.Conv2d(basechannel, 1, kernel_size=1, bias=False)

    def forward(self, input, grid, x_fine, x_abstract=None):
        seg_body, seg_edge = self.Decouple_seg(input, grid)
        # 边缘特征融合
        edge_feat = self.edge_fusion(torch.cat([seg_edge, x_fine], dim=1))
        edge_map = torch.sigmoid(self.edge_out(edge_feat))

        # 风格扰动增强（训练时启用）——可选保留
        #if self.training:
        noise = torch.randn_like(edge_feat) * 0.05
        edge_feat = edge_feat + noise

        # 中间特征融合
        if self.stage == 2:
            seg_mid = self.seg_mid_fusion(seg_body)
        else:
            seg_mid = self.seg_mid_fusion(torch.cat([seg_body, edge_feat], dim=1))

        seg_map = torch.sigmoid(self.seg_mid_out(seg_mid))

        # soft attention 融合
        alpha = seg_map * (1 - edge_map)
        beta = edge_map * (1 - seg_map)
        seg_out = seg_mid * alpha + edge_feat * beta

        # 加入原始内容残差
        seg_out = seg_out + 0.1 * input

        return seg_out, edge_feat, edge_map

    def Decouple_seg(self, input, grid):
        seg_body = F.grid_sample(input, grid)
        seg_edge = input - seg_body
        return seg_body, seg_edge


class StageThreeFusionUnit(nn.Module):
    def __init__(self, input_branches, output_branches, c, dilation=1):
        super().__init__()
        self.input_branches = input_branches
        self.output_branches = output_branches

        self.branches = nn.ModuleList()
        if dilation == 1:
            for i in range(self.input_branches):
                w = c * (2 ** i)
                branch = nn.Sequential(
                    BasicBlock(w, w, dilation=2, multi_grid=1),
                    BasicBlock(w, w, dilation=2, multi_grid=2),
                    BasicBlock(w, w, dilation=2, multi_grid=4)
                )
                self.branches.append(branch)
        elif dilation == 2:
            for i in range(self.input_branches):
                w = c * (2 ** i)
                branch = nn.Sequential(
                    BasicBlock(w, w, dilation=4, multi_grid=1),
                    BasicBlock(w, w, dilation=4, multi_grid=2),
                    BasicBlock(w, w, dilation=4, multi_grid=4)
                )
                self.branches.append(branch)
        elif dilation == 3:
            for i in range(self.input_branches):
                w = c * (2 ** i)
                branch = nn.Sequential(
                    BasicBlock(w, w, dilation=8, multi_grid=1),
                    BasicBlock(w, w, dilation=8, multi_grid=2),
                    BasicBlock(w, w, dilation=8, multi_grid=4)
                )
                self.branches.append(branch)
        elif dilation == 4:
            for i in range(self.input_branches):
                w = c * (2 ** i)
                branch = nn.Sequential(
                    BasicBlock(w, w, dilation=16, multi_grid=1),
                    BasicBlock(w, w, dilation=16, multi_grid=2),
                    BasicBlock(w, w, dilation=16, multi_grid=4)
                )
                self.branches.append(branch)
        else:
            for i in range(self.input_branches):
                w = c * (2 ** i)
                branch = nn.Sequential(
                    BasicBlock(w, w),
                    BasicBlock(w, w),
                    BasicBlock(w, w),
                    BasicBlock(w, w)
                )
                self.branches.append(branch)

        self.fuse_layers = nn.ModuleList()
        for i in range(self.output_branches):
            self.fuse_layers.append(nn.ModuleList())
            for j in range(self.input_branches):
                if i == j:
                    self.fuse_layers[-1].append(nn.Identity())
                elif i < j:
                    self.fuse_layers[-1].append(
                        nn.Sequential(
                            nn.Conv2d(c * (2 ** j), c * (2 ** i), kernel_size=1, stride=1, bias=False),
                            nn.BatchNorm2d(c * (2 ** i), momentum=BN_MOMENTUM),
                            nn.Upsample(scale_factor=2.0 ** (j - i), mode='bilinear')
                        )
                    )
                else:
                    ops = []
                    for k in range(i - j - 1):
                        ops.append(
                            nn.Sequential(
                                nn.Conv2d(c * (2 ** j), c * (2 ** j), kernel_size=3, stride=2, padding=1, bias=False),
                                nn.BatchNorm2d(c * (2 ** j), momentum=BN_MOMENTUM),                        
                                nn.ReLU(inplace=True)
                            )
                        )
                    ops.append(
                        nn.Sequential(
                            nn.Conv2d(c * (2 ** j), c * (2 ** i), kernel_size=3, stride=2, padding=1, bias=False),
                            nn.BatchNorm2d(c * (2 ** i), momentum=BN_MOMENTUM)
                        )
                    )
                    self.fuse_layers[-1].append(nn.Sequential(*ops))

        self.relu = nn.ReLU(inplace=False)
        self.generate_flow = PseudoFlowField(in_channels=48 + 96) 
        self.Fusion = FusionModule(basechannel=48, abstract_channels=96, stage=3)

        

    def forward(self, x, x_fine):
        x = [branch(xi) for branch, xi in zip(self.branches, x)]
        x_fused = []
        x1 = self.fuse_layers[0][0](x[0])
        x2 = self.fuse_layers[0][1](x[1])
        x3 = self.fuse_layers[0][2](x[2])
        
        #print(x3.shape)
        x_down = torch.cat([x2, x3], dim=1)
        #print(f"x1的shape: {x1.shape}, x_down的shape: {x_down.shape}")
        flow_field = self.generate_flow(x1, x_down)
        seg, seg_edge, seg_edge_out = self.Fusion(x1, flow_field, x_fine, x_down)
        for i in range(len(self.fuse_layers)):
            if i == 0:
                x_256 = seg + self.fuse_layers[0][0](x[0])
                xs = self.relu(x_256)
                x_fused.append(xs)

            if i == 1:
                x_1 = self.fuse_layers[1][1](x[1])
                x_2 = self.fuse_layers[1][0](x_256)
                x_128 = x_1 + x_2
                xs = self.relu(x_128)
                x_fused.append(xs)

            if i == 2:
                x_1 = self.fuse_layers[2][2](x[2])
                x_2 = self.fuse_layers[2][0](x_256)
                x_64 = x_1 + x_2
                xs = self.relu(x_64)
                x_fused.append(xs)

        return x_fused, seg_edge, seg_edge_out
