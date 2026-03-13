import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SILogLoss(nn.Module):
    """Scale-Invariant Logarithmic Loss (Eigen et al. 2014).
    Used in AdaBins, BTS, DepthAnything. Handles scale ambiguity in depth."""

    def __init__(self, variance_weight=0.5):
        super().__init__()
        self.variance_weight = variance_weight

    def forward(self, pred, gt):
        mask = gt > 0
        pred = pred[mask]
        gt = gt[mask]
        if pred.numel() == 0:
            return torch.tensor(0.0, device=pred.device)
        log_diff = torch.log(pred + 1e-6) - torch.log(gt + 1e-6)
        silog = torch.mean(log_diff ** 2) - self.variance_weight * (torch.mean(log_diff) ** 2)
        return silog


class GradientLoss(nn.Module):
    """Edge-aware gradient loss. Penalizes differences in depth gradients (dx, dy).
    Used in MiDaS, DPT, and many SOTA depth estimators."""

    def forward(self, pred, gt):
        mask = (gt > 0).float()
        # Gradient in x and y directions
        pred_dx = pred[:, :, :, :-1] - pred[:, :, :, 1:]
        pred_dy = pred[:, :, :-1, :] - pred[:, :, 1:, :]
        gt_dx = gt[:, :, :, :-1] - gt[:, :, :, 1:]
        gt_dy = gt[:, :, :-1, :] - gt[:, :, 1:, :]
        mask_dx = mask[:, :, :, :-1] * mask[:, :, :, 1:]
        mask_dy = mask[:, :, :-1, :] * mask[:, :, 1:, :]

        loss_dx = torch.abs(pred_dx - gt_dx) * mask_dx
        loss_dy = torch.abs(pred_dy - gt_dy) * mask_dy

        count_dx = mask_dx.sum().clamp(min=1)
        count_dy = mask_dy.sum().clamp(min=1)
        return loss_dx.sum() / count_dx + loss_dy.sum() / count_dy


class BerHuLoss(nn.Module):
    """Reverse Huber (BerHu) loss. L1 for small errors, L2 for large errors.
    Used in FCRN (Laina et al. 2016)."""

    def forward(self, pred, gt):
        mask = gt > 0
        pred = pred[mask]
        gt = gt[mask]
        if pred.numel() == 0:
            return torch.tensor(0.0, device=pred.device)
        diff = torch.abs(pred - gt)
        c = 0.2 * diff.max().detach()
        l1 = diff[diff <= c]
        l2 = diff[diff > c]
        loss = l1.sum() + ((l2 ** 2 + c ** 2) / (2 * c)).sum()
        return loss / pred.numel()


class SSIMLoss(nn.Module):
    """Structural Similarity loss for depth maps.
    Used in Monodepth, Monodepth2."""

    def __init__(self, window_size=11):
        super().__init__()
        self.window_size = window_size

    def forward(self, pred, gt):
        mask = (gt > 0).float()
        pred = pred * mask
        gt = gt * mask
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        pad = self.window_size // 2

        mu_pred = F.avg_pool2d(pred, self.window_size, 1, pad)
        mu_gt = F.avg_pool2d(gt, self.window_size, 1, pad)
        sigma_pred = F.avg_pool2d(pred ** 2, self.window_size, 1, pad) - mu_pred ** 2
        sigma_gt = F.avg_pool2d(gt ** 2, self.window_size, 1, pad) - mu_gt ** 2
        sigma_pg = F.avg_pool2d(pred * gt, self.window_size, 1, pad) - mu_pred * mu_gt

        ssim = ((2 * mu_pred * mu_gt + C1) * (2 * sigma_pg + C2)) / \
               ((mu_pred ** 2 + mu_gt ** 2 + C1) * (sigma_pred + sigma_gt + C2))

        mask_pooled = F.avg_pool2d(mask, self.window_size, 1, pad)
        valid = mask_pooled > 0.5
        if valid.sum() == 0:
            return torch.tensor(0.0, device=pred.device)
        return (1 - ssim[valid]).mean()


class DepthLoss(nn.Module):
    """Combined depth loss with toggleable components.

    Args:
        use_l1:       L1 loss (default: True)
        use_silog:    Scale-Invariant Log loss (default: False)
        use_gradient: Edge-aware gradient loss (default: False)
        use_berhu:    BerHu loss (default: False)
        use_ssim:     SSIM loss (default: False)
        w_l1, w_silog, w_gradient, w_berhu, w_ssim: weights for each loss
    """

    def __init__(self, use_l1=True, use_silog=False, use_gradient=False,
                 use_berhu=False, use_ssim=False,
                 w_l1=1.0, w_silog=0.5, w_gradient=0.5,
                 w_berhu=1.0, w_ssim=0.5):
        super().__init__()
        self.components = []

        if use_l1:
            self.l1 = nn.L1Loss()
            self.w_l1 = w_l1
            self.components.append('L1')
        if use_silog:
            self.silog = SILogLoss()
            self.w_silog = w_silog
            self.components.append('SILog')
        if use_gradient:
            self.gradient = GradientLoss()
            self.w_gradient = w_gradient
            self.components.append('Grad')
        if use_berhu:
            self.berhu = BerHuLoss()
            self.w_berhu = w_berhu
            self.components.append('BerHu')
        if use_ssim:
            self.ssim = SSIMLoss()
            self.w_ssim = w_ssim
            self.components.append('SSIM')

        self.use_l1 = use_l1
        self.use_silog = use_silog
        self.use_gradient = use_gradient
        self.use_berhu = use_berhu
        self.use_ssim = use_ssim

    def forward(self, pred, gt):
        mask = gt > 0
        loss = torch.tensor(0.0, device=pred.device)

        if self.use_l1:
            loss = loss + self.w_l1 * self.l1(pred[mask], gt[mask])
        if self.use_silog:
            loss = loss + self.w_silog * self.silog(pred, gt)
        if self.use_gradient:
            loss = loss + self.w_gradient * self.gradient(pred, gt)
        if self.use_berhu:
            loss = loss + self.w_berhu * self.berhu(pred, gt)
        if self.use_ssim:
            loss = loss + self.w_ssim * self.ssim(pred, gt)

        return loss

    def __repr__(self):
        return f"DepthLoss(components={self.components})"


def compute_errors(gt, pred):
    """Computation of error metrics between predicted and ground truth depths."""
    mask = gt > 0
    pred = pred[mask]
    gt = gt[mask]

    thresh = np.maximum((gt / pred), (pred / gt))
    a1 = (thresh < 1.25     ).mean()
    a2 = (thresh < 1.25 ** 2).mean()
    a3 = (thresh < 1.25 ** 3).mean()

    rmse = (gt - pred) ** 2
    rmse = np.sqrt(rmse.mean())
    if rmse != rmse:
        rmse = 0.0
    if a1 != a1:
        a1 = 0.0
    if a2 != a2:
        a2 = 0.0
    if a3 != a3:
        a3 = 0.0

    abs_rel = np.mean(np.abs(gt - pred) / gt)
    log_10 = (np.abs(np.log10(gt) - np.log10(pred))).mean()
    mae = (np.abs(gt - pred)).mean()
    if abs_rel != abs_rel:
        abs_rel = 0.0
    if log_10 != log_10:
        log_10 = 0.0
    if mae != mae:
        mae = 0.0

    return abs_rel, rmse, a1, a2, a3, log_10, mae
