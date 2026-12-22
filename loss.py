import torch
import torch.nn as nn
import torch.nn.functional as F


def gaussian(window_size, sigma):
    offset = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    gauss = torch.exp(-offset.square() / (2 * sigma ** 2))
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window


def ssim(img1, img2, window_size=11, size_average=True):
    # 检查图像数据范围，确保在[0,1]之间
    max_val = 1

    (_, channel, _, _) = img1.size()
    window = create_window(window_size, channel).to(img1)

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    # 添加数值稳定性保护
    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2
    C3 = 1e-8  # 额外的稳定性常数

    # 使用安全的除法操作
    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + C3

    ssim_map = numerator / denominator

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


class MultiLoss(nn.Module):
    """L1 and SSIM for the published model. Optional terms retain the ablation settings."""

    def __init__(self, device, alpha=0.0, gamma=0.0, delta=1.0):
        super().__init__()
        self.alpha = alpha  # 光谱损失权重
        self.gamma = gamma  # 梯度损失权重
        self.delta = delta  # SSIM损失权重

        # 确保设备设置正确
        self.device = device

    def spectral_loss(self, output, target):
        """光谱一致性损失"""
        # 确保不会出现除以零的情况
        dot_product = torch.sum(output * target, dim=1)
        norm_output = torch.norm(output, dim=1, keepdim=False)
        norm_target = torch.norm(target, dim=1, keepdim=False)

        # 添加小量防止数值不稳定
        cos_theta = dot_product / (norm_output * norm_target + 1e-6)
        # 确保cos_theta在有效的[-1,1]范围内
        cos_theta = torch.clamp(cos_theta, -1.0 + 1e-6, 1.0 - 1e-6)
        return torch.mean(torch.acos(cos_theta))

    def gradient_loss(self, output, target):
        # 同理，梯度在 [0,1] 域内计算更匹配 SSIM 的尺度
        out01 = (output + 1.0) * 0.5
        tgt01 = (target + 1.0) * 0.5
        odx, ody = self._image_gradients(out01)
        tdx, tdy = self._image_gradients(tgt01)
        return F.l1_loss(odx, tdx) + F.l1_loss(ody, tdy)

    def _image_gradients(self, img):
        """计算图像的水平和垂直梯度"""
        # 添加填充以保持原始尺寸
        pad_x = (0, 0, 1, 0)  # (左, 右, 上, 下)
        pad_y = (0, 1, 0, 0)

        dx = F.pad(img, pad_y, mode='replicate')[:, :, :, 1:] - F.pad(img, pad_y, mode='replicate')[:, :, :, :-1]
        dy = F.pad(img, pad_x, mode='replicate')[:, :, 1:, :] - F.pad(img, pad_x, mode='replicate')[:, :, :-1, :]

        return dx, dy

    def ssim_loss(self, img1, img2, window_size=11, size_average=True):
        # 将 [-1,1] -> [0,1]
        img1_01 = (img1 + 1.0) * 0.5
        img2_01 = (img2 + 1.0) * 0.5
        ssim_value = ssim(img1_01, img2_01, window_size, size_average)  # C1/C2 对应 max_val=1
        return 1 - ssim_value

    def forward(self, output, target):
        total = F.l1_loss(output, target)
        components = {"l1_loss": total.item()}
        terms = (
            ("spec_loss", self.alpha, self.spectral_loss),
            ("grad_loss", self.gamma, self.gradient_loss),
            ("ssim_loss", self.delta, self.ssim_loss),
        )
        for name, weight, compute in terms:
            # Do not build the inactive loss graph. Zero times NaN is still NaN.
            if weight:
                value = compute(output, target)
                total = total + weight * value
                components[name] = value.item()
        return total, components
