import torch
import torch.nn as nn
import torch.nn.functional as F

BN_MOMENTUM = 0.1

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, dilation=1, multi_grid=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=dilation * multi_grid,
                               dilation=dilation * multi_grid, bias=False)
        self.bn1 = nn.BatchNorm2d(planes, momentum=BN_MOMENTUM)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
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

class StyleFusionModule(nn.Module):
    """
    简化版融合模块，去除边缘解耦，保留多尺度通道融合和风格特征变换
    """

    def __init__(self, basechannel, abstract_channels=None):
        super(StyleFusionModule, self).__init__()
        if abstract_channels is None:
            abstract_channels = basechannel

        # 通道融合，输入是多尺度通道特征
        self.style_fusion = nn.Sequential(
            nn.Conv2d(abstract_channels, basechannel, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(basechannel, basechannel, kernel_size=1),
            nn.ReLU(inplace=True)
        )

        self.output_conv = nn.Conv2d(basechannel, basechannel, kernel_size=1)

    def forward(self, x_fine, x_abstract):
        """
        x_fine: 精细特征，shape与basechannel一致
        x_abstract: 抽象风格特征，通道数可能不同
        """
        x_abstract = self.style_fusion(x_abstract)
        fused = x_fine + x_abstract  # 直接相加融合
        out = self.output_conv(fused)
        return out


class StageThreeFusionUnit_Style(nn.Module):
    def __init__(self, input_branches, output_branches, c, dilation=1):
        super().__init__()
        self.input_branches = input_branches
        self.output_branches = output_branches

        self.branches = nn.ModuleList()
        # 这里保留多尺度BasicBlock，保持类似原来多分支设计
        for i in range(self.input_branches):
            w = c * (2 ** i)
            branch = nn.Sequential(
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
                            nn.Upsample(scale_factor=2.0 ** (j - i), mode='bilinear', align_corners=True)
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

        self.relu = nn.ReLU(inplace=True)

        # 替代流场生成与边缘融合，改用简单的风格融合模块
        self.Fusion = StyleFusionModule(basechannel=48, abstract_channels=288)

    def forward(self, x, x_fine):
        """
        x: list of multi-scale inputs,长度 = input_branches
        x_fine: 较精细的特征图（如主干网络输出），通道数 = c * 2，维度同x[0]

        返回:
            x_fused: list，长度=output_branches，融合后的多尺度特征
            seg_edge: None (风格编码器不输出边缘解耦特征)
            seg_edge_out: None
        """
        # 多分支基本卷积处理
        x = [branch(xi) for branch, xi in zip(self.branches, x)]

        # 多尺度融合
        x_fused = []
        for i in range(self.output_branches):
            fused_sum = 0
            for j in range(self.input_branches):
                fused_sum = fused_sum + self.fuse_layers[i][j](x[j])
            x_fused.append(self.relu(fused_sum))
        
        # 统一x_fused[1:]空间尺寸到x_fused[0]
        target_size = x_fused[0].shape[-2:]  # (H, W)
        x_fused_resized = [x_fused[0]] + [
            F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            for feat in x_fused[1:]
        ]

         # 用x_fine和x_fused_resized[1:]做风格融合（保证输入输出结构保持一致）
        fused_style = self.Fusion(x_fine, torch.cat(x_fused_resized[1:], dim=1))

        # 替换x_fused[0]为风格融合后的特征
        x_fused[0] = fused_style

        return x_fused, None, None