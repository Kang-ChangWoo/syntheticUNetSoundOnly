"""
Training script for SH-Bridge Knowledge Distillation.

Losses:
  L_depth_a:   audio branch depth loss
  L_depth_v:   visual branch depth loss
  L_sh_gt:     visual SH coeffs guided by GT depth SH projection
  L_sh_bridge: align audio SH coeffs with visual SH coeffs (detached)

Total = L_depth_a + L_depth_v
      + lam_sh_gt    * L_sh_gt
      + lam_sh_bridge * L_sh_bridge
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dataloader.SoundSpaces_KD_Dataset import SoundSpacesKDDataset
from models.kd_sh_bridge_model import SHDistillFramework
from utils.utils_criterion import compute_errors, DepthLoss

import time
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import hydra
from omegaconf import DictConfig


# ----------------------------------------------------------------
# SH coefficient losses
# ----------------------------------------------------------------
def project_depth_to_sh_coeffs(depth, sh_basis, eps=1e-6):
    """Project depth map onto SH basis.
    depth:    [B, 1, H, W]
    sh_basis: [n_sh, H, W]
    returns:  [B, n_sh]
    """
    basis = sh_basis[None]            # [1, n_sh, H, W]
    d = depth[:, 0:1]                 # [B, 1, H, W]
    num = (d * basis).sum(dim=(2, 3)) # [B, n_sh]
    den = (basis * basis).sum(dim=(2, 3)) + eps
    return num / den


def coeff_direction_loss(c1, c2, eps=1e-6):
    """Cosine direction loss (scale-invariant)."""
    c1 = F.normalize(c1, dim=-1, eps=eps)
    c2 = F.normalize(c2, dim=-1, eps=eps)
    return (1.0 - (c1 * c2).sum(dim=-1)).mean()


# ----------------------------------------------------------------
# Visualization
# ----------------------------------------------------------------
def save_kd_vis(vis_data, epoch, vis_dir, max_depth):
    epoch_dir = os.path.join(vis_dir, f'epoch_{epoch:03d}')
    os.makedirs(epoch_dir, exist_ok=True)

    for i, item in enumerate(vis_data):
        fig, axes = plt.subplots(1, 5, figsize=(25, 5))

        # RGB
        rgb = item['rgb']
        axes[0].imshow((rgb * 255).astype(np.uint8) if rgb.max() <= 1.0 else rgb)
        axes[0].set_title('ERP RGB')
        axes[0].axis('off')

        # GT Depth
        gt_d = item['gt_depth']
        if gt_d.ndim == 3 and gt_d.shape[0] == 1:
            gt_d = gt_d[0]
        gt_masked = np.ma.masked_where(gt_d <= 0, gt_d)
        im1 = axes[1].imshow(gt_masked, cmap='plasma', vmin=0, vmax=max_depth)
        axes[1].set_title('GT Depth')
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        # Audio pred
        pa = item['pred_audio']
        if pa.ndim == 3 and pa.shape[0] == 1:
            pa = pa[0]
        im2 = axes[2].imshow(pa, cmap='plasma', vmin=0, vmax=max_depth)
        axes[2].set_title('Audio Depth')
        axes[2].axis('off')
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        # Visual pred
        pv = item['pred_visual']
        if pv.ndim == 3 and pv.shape[0] == 1:
            pv = pv[0]
        im3 = axes[3].imshow(pv, cmap='plasma', vmin=0, vmax=max_depth)
        axes[3].set_title('Visual Depth')
        axes[3].axis('off')
        plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

        # Spectrogram
        inp = item['spec']
        if inp.ndim == 3 and inp.shape[0] == 2:
            spec = np.log10(inp.mean(axis=0) + 1e-10)
        else:
            spec = np.log10(inp + 1e-10)
        axes[4].imshow(spec, cmap='magma', aspect='auto', origin='lower')
        axes[4].set_title('Spectrogram')
        axes[4].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(epoch_dir, f'sample_{i:04d}.png'), dpi=150, bbox_inches='tight')
        plt.close()


# ----------------------------------------------------------------
# Main
# ----------------------------------------------------------------
@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(f"Project directory: {project_dir}")

    if cfg.mode.mode != 'train':
        raise Exception('This script is for training only.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_GPU = torch.cuda.device_count()
    print(f"{n_GPU} {device} device is used")

    batch_size = cfg.mode.batch_size

    # ---- Dataset ----
    train_set = SoundSpacesKDDataset(cfg, split='train')
    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=cfg.mode.shuffle, num_workers=cfg.mode.num_threads)
    print(f'Train Dataset of {len(train_set)} instances')

    do_val = cfg.mode.validation
    if do_val:
        val_set = SoundSpacesKDDataset(cfg, split='val')
        val_loader = DataLoader(val_set, batch_size=batch_size,
                                shuffle=False, num_workers=cfg.mode.num_threads)
        print(f'Validation Dataset of {len(val_set)} instances')

    # ---- Model ----
    n_sh = getattr(cfg.model, 'n_sh', 4)
    d_model = getattr(cfg.model, 'd_model', 256)
    n_heads = getattr(cfg.model, 'n_heads', 8)
    H_erp = int(cfg.dataset.images_size[0])
    W_erp = int(cfg.dataset.images_size[1])

    model = SHDistillFramework(
        cfg, base_ch=64, n_sh=n_sh, d_model=d_model, n_heads=n_heads,
        H_erp=H_erp, W_erp=W_erp,
    )
    if n_GPU > 0:
        model = model.cuda()
        model = nn.DataParallel(model, list(range(n_GPU)))
    print(f'Model: {cfg.model.name}')

    # ---- Losses ----
    criterion = DepthLoss(
        use_l1=getattr(cfg.mode, 'use_l1', True),
        use_silog=getattr(cfg.mode, 'use_silog', False),
        use_gradient=getattr(cfg.mode, 'use_gradient', False),
        use_berhu=getattr(cfg.mode, 'use_berhu', False),
        use_ssim=getattr(cfg.mode, 'use_ssim', False),
        w_l1=getattr(cfg.mode, 'w_l1', 1.0),
        w_silog=getattr(cfg.mode, 'w_silog', 0.5),
        w_gradient=getattr(cfg.mode, 'w_gradient', 0.5),
        w_berhu=getattr(cfg.mode, 'w_berhu', 1.0),
        w_ssim=getattr(cfg.mode, 'w_ssim', 0.5),
    ).to(device)
    print(f'Loss: {criterion}')

    lam_sh_gt = getattr(cfg.model, 'lam_sh_gt', 0.1)
    lam_sh_bridge = getattr(cfg.model, 'lam_sh_bridge', 0.1)
    print(f'KD lambdas: sh_gt={lam_sh_gt}, sh_bridge={lam_sh_bridge}')

    # SH basis for projection (from model buffer)
    raw_model = model.module if hasattr(model, 'module') else model
    sh_basis = raw_model.sh_basis  # [n_sh, H, W]

    # ---- Optimizer ----
    lr = cfg.mode.learning_rate
    if cfg.mode.optimizer == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif cfg.mode.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    elif cfg.mode.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    # ---- Experiment name ----
    experiment_name = (cfg.model.generator + '_' + cfg.dataset.name + '_'
                       + 'BS' + str(batch_size) + '_'
                       + 'Lr' + str(lr) + '_'
                       + cfg.mode.optimizer + '_' + cfg.mode.experiment_name)

    path_check = os.path.join(project_dir, 'checkpoints', experiment_name)
    os.makedirs(path_check, exist_ok=True)
    vis_dir = os.path.join(project_dir, 'outputs', experiment_name, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    log_dir = os.path.join(project_dir, 'outputs', experiment_name, 'logs')
    os.makedirs(log_dir, exist_ok=True)

    with open(os.path.join(log_dir, 'architecture.txt'), 'w') as f:
        f.write(f"Model: {cfg.model.name}\n")
        f.write(f"n_sh: {n_sh}, d_model: {d_model}\n")
        f.write(f"lam_sh_gt: {lam_sh_gt}, lam_sh_bridge: {lam_sh_bridge}\n")
        f.write(str(model))

    # ---- Resume ----
    if cfg.mode.checkpoints is None:
        checkpoint_epoch = 1
    else:
        ckpt_path = os.path.join(path_check, f'checkpoint_{cfg.mode.checkpoints}.pth')
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        checkpoint_epoch = ckpt["epoch"] + 1

    nb_epochs = cfg.mode.epochs
    print(f"Learning rate: {lr}")

    best_abs_rel = float('inf')

    if do_val:
        n_vis = min(20, len(val_set))
        vis_indices = set(np.linspace(0, len(val_set) - 1, n_vis, dtype=int).tolist())

    max_depth = cfg.dataset.max_depth

    # ================================================================
    # Training loop
    # ================================================================
    for epoch in range(checkpoint_epoch, nb_epochs + 1):
        t0 = time.time()
        batch_loss_list = []
        model.train()

        for i, (audio, rgb, gtdepth) in enumerate(train_loader):
            audio = audio.to(device)
            rgb = rgb.to(device)
            gtdepth = gtdepth.to(device)

            optimizer.zero_grad()

            depth_a, depth_v, aux_a, aux_v = model(audio, rgb, return_aux=True)

            # Depth losses
            loss_depth_a = criterion(depth_a, gtdepth)
            loss_depth_v = criterion(depth_v, gtdepth)

            # SH GT guidance: visual SH coeffs should match GT depth's SH
            sh_gt = project_depth_to_sh_coeffs(gtdepth, sh_basis)
            loss_sh_gt = coeff_direction_loss(aux_v["sh_coeffs"], sh_gt)

            # SH bridge: audio SH should align with visual SH (detach visual)
            loss_sh_bridge = coeff_direction_loss(
                aux_a["sh_coeffs"], aux_v["sh_coeffs"].detach()
            )

            loss = (loss_depth_a + loss_depth_v
                    + lam_sh_gt * loss_sh_gt
                    + lam_sh_bridge * loss_sh_bridge)

            loss.backward()
            optimizer.step()
            batch_loss_list.append(loss.item())

            total_batches = len(train_loader)
            if (i + 1) % max(1, total_batches // 10) == 0 or (i + 1) == total_batches:
                pct = (i + 1) / total_batches * 100
                print(f'  Epoch {epoch} - {i+1}/{total_batches} ({pct:.0f}%) '
                      f'- Loss: {np.mean(batch_loss_list):.4f}', end='\r')

        epoch_time = time.time() - t0
        print(f'Epoch [{epoch}/{nb_epochs}] Loss: {np.mean(batch_loss_list):.4f} '
              f'Time: {epoch_time:.1f}s' + ' ' * 40)

        # ---- Validation ----
        if do_val:
            model.eval()
            errors_a, errors_v = [], []
            batch_loss_val = []
            vis_data = []
            do_vis = (epoch % 5 == 0)

            with torch.no_grad():
                for batch_idx, (audio_v, rgb_v, gtdepth_v) in enumerate(val_loader):
                    audio_v = audio_v.to(device)
                    rgb_v = rgb_v.to(device)
                    gtdepth_v = gtdepth_v.to(device)

                    depth_a_v, depth_v_v = model(audio_v, rgb_v, return_aux=False)
                    loss_val = criterion(depth_a_v, gtdepth_v) + criterion(depth_v_v, gtdepth_v)
                    batch_loss_val.append(loss_val.item())

                    for idx in range(depth_a_v.shape[0]):
                        ds_idx = batch_idx * batch_size + idx
                        if ds_idx >= len(val_set.samples):
                            break

                        if cfg.dataset.depth_norm:
                            ug = gtdepth_v[idx].cpu().numpy() * max_depth
                            up_a = depth_a_v[idx].cpu().numpy() * max_depth
                            up_v = depth_v_v[idx].cpu().numpy() * max_depth
                        else:
                            ug = gtdepth_v[idx].cpu().numpy()
                            up_a = depth_a_v[idx].cpu().numpy()
                            up_v = depth_v_v[idx].cpu().numpy()

                        errors_a.append(compute_errors(ug, up_a))
                        errors_v.append(compute_errors(ug, up_v))

                        if do_vis and ds_idx in vis_indices:
                            vis_data.append({
                                'rgb': rgb_v[idx].cpu().numpy().transpose(1, 2, 0),
                                'gt_depth': ug,
                                'pred_audio': up_a,
                                'pred_visual': up_v,
                                'spec': audio_v[idx].cpu().numpy(),
                            })

            me_a = np.array(errors_a).mean(0)
            me_v = np.array(errors_v).mean(0)
            print(f'  Val | Audio  ABS_REL: {me_a[0]:.4f} RMSE: {me_a[1]:.4f} '
                  f'D1: {me_a[2]:.4f} D2: {me_a[3]:.4f} D3: {me_a[4]:.4f}')
            print(f'  Val | Visual ABS_REL: {me_v[0]:.4f} RMSE: {me_v[1]:.4f} '
                  f'D1: {me_v[2]:.4f} (ref only)')

            if do_vis and vis_data:
                save_kd_vis(vis_data, epoch, vis_dir, max_depth)
                print(f'  Saved {len(vis_data)} visualizations')

            # Track best by audio abs_rel (primary target)
            abs_rel_a = me_a[0]
            if abs_rel_a < best_abs_rel:
                best_abs_rel = abs_rel_a
                state = {
                    'epoch': epoch,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'best_abs_rel': best_abs_rel,
                    'best_abs_rel_visual': me_v[0],
                }
                torch.save(state, os.path.join(path_check, 'best_model.pth'))
                print(f'  >> Saved best model (Audio ABS_REL: {best_abs_rel:.4f})')

        # ---- Periodic checkpoint ----
        if epoch % cfg.mode.saving_checkpoints == 0:
            state = {
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_abs_rel': best_abs_rel,
            }
            torch.save(state, os.path.join(path_check, f'checkpoint_{epoch}.pth'))
            print(f'  Saved checkpoint at epoch {epoch}')

    print(f'\nTraining complete. Best Audio ABS_REL: {best_abs_rel:.4f}')


if __name__ == '__main__':
    main()
