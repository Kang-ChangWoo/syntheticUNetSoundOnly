import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dataloader.SoundSpaces_Dataset import SoundSpacesDataset

from models.film_fusion_model import FiLMFusionUNet
from models.crossattn_fusion_model import CrossAttnFusionUNet
from models.crossattn_fusion_model_v2 import CrossAttnFusionUNet as CrossAttnFusionUNetV2
from models.crossattn_fusion_model_v3 import DepthLowPlusResidualUNet as CrossAttnFusionUNetV3
from models.mapstack_fusion_model import MapStackFusionUNet
import torch.nn as nn

from utils.utils_criterion import compute_errors, DepthLoss

import time
import os
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import hydra
from omegaconf import DictConfig


# ---------- SH1 coefficient direction alignment loss ----------

def project_depth_to_sh1coeff(pred_depth, sh1_basis, eps=1e-6):
    """
    pred_depth: [B,1,H,W]
    sh1_basis:  [4,H,W]
    returns:    [B,4]
    """
    basis = sh1_basis[None, :, :, :]               # [1,4,H,W]
    d = pred_depth[:, 0:1, :, :]                   # [B,1,H,W]
    num = (d * basis).sum(dim=(2, 3))              # [B,4]
    den = (basis * basis).sum(dim=(2, 3)) + eps    # [1,4]
    coeff = num / den
    return coeff


def coeff_direction_loss(c_depth, c_foa, eps=1e-6):
    c_depth = F.normalize(c_depth, dim=-1, eps=eps)
    c_foa = F.normalize(c_foa, dim=-1, eps=eps)
    cos = (c_depth * c_foa).sum(dim=-1)
    return (1.0 - cos).mean()


def load_gt_rgb(dataset_dir, scene, sample_idx, depth_type, h=256, w=512):
    """Load GT RGB from disk. Returns (H, W, 3) float [0,1] or None."""
    if depth_type == 'erp':
        rgb_path = os.path.join(dataset_dir, scene, 'erp_rgb', f'erp_{sample_idx}.png')
    else:
        rgb_path = os.path.join(dataset_dir, scene, 'pinhole_rgb', f'pinhole_{sample_idx}.png')
    if os.path.exists(rgb_path):
        img = Image.open(rgb_path).convert('RGB').resize((w, h), Image.BILINEAR)
        return np.array(img, dtype=np.float32) / 255.0
    return None


def save_visualizations(vis_data, epoch, vis_dir, max_depth):
    """Save 4-panel PNGs: GT RGB | GT Depth (plasma) | Pred Depth (plasma) | Spectrogram (magma)."""
    epoch_dir = os.path.join(vis_dir, f'epoch_{epoch:03d}')
    os.makedirs(epoch_dir, exist_ok=True)

    for i, item in enumerate(vis_data):
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        gt_rgb = item['gt_rgb']
        if gt_rgb is not None:
            disp = (gt_rgb * 255).astype(np.uint8) if gt_rgb.max() <= 1.0 and gt_rgb.max() > 0 else gt_rgb
            axes[0].imshow(disp)
        else:
            axes[0].text(0.5, 0.5, 'No RGB', ha='center', va='center', transform=axes[0].transAxes)
        axes[0].set_title('GT RGB')
        axes[0].axis('off')

        gt_d = item['gt_depth']
        if gt_d.ndim == 3 and gt_d.shape[0] == 1:
            gt_d = gt_d[0]
        gt_masked = np.ma.masked_where(gt_d <= 0, gt_d)
        im1 = axes[1].imshow(gt_masked, cmap='plasma', vmin=0, vmax=max_depth)
        axes[1].set_title('GT Depth')
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        pred_d = item['pred_depth']
        if pred_d.ndim == 3 and pred_d.shape[0] == 1:
            pred_d = pred_d[0]
        im2 = axes[2].imshow(pred_d, cmap='plasma', vmin=0, vmax=max_depth)
        axes[2].set_title('Pred Depth')
        axes[2].axis('off')
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        inp = item['input']
        if inp.ndim == 3 and inp.shape[0] == 2:
            spec = np.log10(inp.mean(axis=0) + 1e-10)
        else:
            spec = np.log10(inp + 1e-10)
        axes[3].imshow(spec, cmap='magma', aspect='auto', origin='lower')
        axes[3].set_title('Spectrogram')
        axes[3].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(epoch_dir, f'sample_{i:04d}.png'), dpi=150, bbox_inches='tight')
        plt.close()


def build_model(cfg):
    """Build fusion model based on config."""
    model_name = cfg.model.name
    num_downs = 7 if cfg.model.generator == 'unet_128' else 8
    sh_dim = getattr(cfg.model, 'sh_dim', 4)
    d_model = getattr(cfg.model, 'd_model', 256)

    if model_name == 'film_fusion':
        model = FiLMFusionUNet(
            cfg, input_nc=2, output_nc=1, num_downs=num_downs, ngf=64,
            sh_dim=sh_dim, d_model=d_model
        )
    elif model_name == 'crossattn_fusion':
        n_heads = getattr(cfg.model, 'n_heads', 8)
        model = CrossAttnFusionUNet(
            cfg, input_nc=2, output_nc=1, base_ch=64,
            sh_dim=sh_dim, d_model=d_model, n_heads=n_heads
        )
    elif model_name == 'crossattn_fusion_v2':
        n_heads = getattr(cfg.model, 'n_heads', 8)
        film_hidden = getattr(cfg.model, 'film_hidden', 64)
        model = CrossAttnFusionUNetV2(
            cfg, input_nc=2, output_nc=1, base_ch=64,
            sh_dim=sh_dim, d_model=d_model, n_heads=n_heads,
            film_hidden=film_hidden
        )
    elif model_name == 'crossattn_fusion_v3':
        film_hidden = getattr(cfg.model, 'film_hidden', 64)
        H_erp = int(cfg.dataset.images_size[0])
        W_erp = int(cfg.dataset.images_size[1])
        model = CrossAttnFusionUNetV3(
            cfg, input_nc=2, output_nc=1, base_ch=64,
            sh_dim=sh_dim, film_hidden=film_hidden,
            H_erp=H_erp, W_erp=W_erp
        )
    elif model_name == 'mapstack_fusion':
        model = MapStackFusionUNet(
            cfg, input_nc=2, output_nc=1, num_downs=num_downs, ngf=64,
            sh_dim=sh_dim
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    working_dir = os.getcwd()
    print(f"Project directory: {project_dir}")
    print(f"Working directory: {working_dir}")

    if cfg.mode.mode != 'train':
        raise Exception('This script is for training only. Please run test_fusion.py for evaluation')

    # ------------ GPU config ------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_GPU = torch.cuda.device_count()
    print("{} {} device is used".format(n_GPU, device))

    batch_size = cfg.mode.batch_size

    # ------------ Create dataset (scene-level 8:1:1 split) -----------
    train_set = SoundSpacesDataset(cfg, split='train')
    if cfg.mode.validation:
        val_set = SoundSpacesDataset(cfg, split='val')

    print(f'Train Dataset of {len(train_set)} instances')
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=cfg.mode.shuffle, num_workers=cfg.mode.num_threads)

    if cfg.mode.validation:
        print(f'Validation Dataset of {len(val_set)} instances')
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=cfg.mode.num_threads)

    # ---------- Load Model ----------
    model = build_model(cfg)
    if n_GPU > 0:
        model = model.cuda()
        model = nn.DataParallel(model, list(range(n_GPU)))
    print('Model used:', cfg.model.name)

    # ---------- Criterion & Optimizers ----------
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

    learning_rate = cfg.mode.learning_rate

    if cfg.mode.optimizer == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    elif cfg.mode.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    elif cfg.mode.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    # ---------- Experiment name ----------
    experiment_name = (cfg.model.generator + '_' + cfg.dataset.name + '_'
                       + 'BS' + str(cfg.mode.batch_size) + '_'
                       + 'Lr' + str(cfg.mode.learning_rate) + '_'
                       + cfg.mode.optimizer + '_' + cfg.mode.experiment_name)

    # ---------- Output directories (absolute paths) ----------
    path_check = os.path.join(project_dir, 'checkpoints', experiment_name)
    os.makedirs(path_check, exist_ok=True)

    vis_dir = os.path.join(project_dir, 'outputs', experiment_name, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)
    print(f'Visualizations will be saved to: {vis_dir}')

    log_dir = os.path.join(project_dir, 'outputs', experiment_name, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, 'architecture.txt'), 'w') as f:
        f.write(f"Dataset: {cfg.dataset.name}\n")
        f.write(f"Model: {cfg.model.name}\n")
        f.write(f"Batch size: {batch_size}\n")
        f.write(f"Image size: {list(cfg.dataset.images_size)}\n")
        f.write(f"Depth norm: {cfg.dataset.depth_norm}\n")
        f.write(f"Input type: echoes + ambisonic (FOA)\n")
        f.write(f"Learning rate: {learning_rate}\n")
        f.write(f"Optimizer: {cfg.mode.optimizer}\n")
        f.write(f"Generator: {cfg.model.generator}\n")
        f.write(str(model))

    # ---------- Resume from checkpoint ----------
    if cfg.mode.checkpoints is None:
        checkpoint_epoch = 1
    else:
        load_epoch = cfg.mode.checkpoints
        ckpt_path = os.path.join(path_check, 'checkpoint_' + str(load_epoch) + '.pth')
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        checkpoint_epoch = checkpoint["epoch"] + 1

    nb_epochs = cfg.mode.epochs

    for param_group in optimizer.param_groups:
        print("Learning rate used: {}".format(param_group['lr']))

    # ---------- Coeff direction loss config (v3) ----------
    use_coeff_dir = (cfg.model.name == 'crossattn_fusion_v3')
    lam_coeff_dir = getattr(cfg.model, 'lam_coeff_dir', 0.1) if use_coeff_dir else 0.0
    if use_coeff_dir:
        raw_model = model.module if hasattr(model, 'module') else model
        sh1_basis = raw_model.sh1_basis  # buffer, auto device
        print(f'Coeff direction loss enabled (lambda={lam_coeff_dir})')

    # ---------- Best model tracking ----------
    best_abs_rel = float('inf')

    if cfg.mode.validation:
        n_vis_samples = min(20, len(val_set))
        vis_indices = set(np.linspace(0, len(val_set) - 1, n_vis_samples, dtype=int).tolist())
        print(f'Selected {len(vis_indices)} fixed validation samples for visualization')

    dataset_dir = cfg.dataset.dataset_dir
    depth_type = cfg.dataset.depth_type
    target_h, target_w = int(cfg.dataset.images_size[0]), int(cfg.dataset.images_size[1])

    for epoch in range(checkpoint_epoch, nb_epochs + 1):

        t0 = time.time()
        batch_loss = []

        # ------ Training ---------
        model.train()

        for i, batch_data in enumerate(train_loader):
            audio, gtdepth, ambi = batch_data

            audio = audio.to(device)
            gtdepth = gtdepth.to(device)
            ambi = ambi.to(device)

            optimizer.zero_grad()

            if use_coeff_dir:
                depth_pred, aux = model(audio, ambi, return_aux=True)
            else:
                depth_pred = model(audio, ambi)

            loss = criterion(depth_pred, gtdepth)

            if use_coeff_dir:
                c_pred = project_depth_to_sh1coeff(depth_pred, sh1_basis)
                loss_dir = coeff_direction_loss(c_pred, aux["coeff_foa"])
                loss = loss + lam_coeff_dir * loss_dir

            batch_loss.append(loss.item())

            loss.backward()
            optimizer.step()

            total_batches = len(train_loader)
            if (i + 1) % max(1, total_batches // 10) == 0 or (i + 1) == total_batches:
                progress = (i + 1) / total_batches * 100
                print(f'  Epoch {epoch} - {i+1}/{total_batches} ({progress:.0f}%) - Loss: {np.mean(batch_loss):.4f}', end='\r')

        epoch_time = time.time() - t0
        print(f'Epoch [{epoch}/{nb_epochs}] Loss: {np.mean(batch_loss):.4f} Time: {epoch_time:.1f}s' + ' ' * 30)

        # ------- Validation ------------
        if cfg.mode.validation:
            model.eval()
            errors = []
            batch_loss_val = []
            vis_data = []
            do_vis = (epoch % 5 == 0)

            with torch.no_grad():
                for batch_idx, batch_data_val in enumerate(val_loader):
                    audio_val, gtdepth_val, ambi_val = batch_data_val

                    audio_val = audio_val.to(device)
                    gtdepth_val = gtdepth_val.to(device)
                    ambi_val = ambi_val.to(device)

                    depth_pred_val = model(audio_val, ambi_val)

                    loss_val = criterion(depth_pred_val, gtdepth_val)
                    batch_loss_val.append(loss_val.item())

                    for idx in range(depth_pred_val.shape[0]):
                        dataset_idx = batch_idx * batch_size + idx
                        if dataset_idx >= len(val_set.samples):
                            break

                        if cfg.dataset.depth_norm:
                            unscaledgt = gtdepth_val[idx].cpu().numpy() * cfg.dataset.max_depth
                            unscaledpred = depth_pred_val[idx].cpu().numpy() * cfg.dataset.max_depth
                        else:
                            unscaledgt = gtdepth_val[idx].cpu().numpy()
                            unscaledpred = depth_pred_val[idx].cpu().numpy()

                        errors.append(compute_errors(unscaledgt, unscaledpred))

                        if do_vis and dataset_idx in vis_indices:
                            scene_id, step_idx = val_set.samples[dataset_idx]
                            gt_rgb = load_gt_rgb(dataset_dir, scene_id, step_idx, depth_type, target_h, target_w)
                            vis_data.append({
                                'gt_rgb': gt_rgb,
                                'gt_depth': unscaledgt,
                                'pred_depth': unscaledpred,
                                'input': audio_val[idx].cpu().numpy(),
                            })

                mean_errors = np.array(errors).mean(0)
                abs_rel = mean_errors[0]
                print(f'  Val Loss: {np.mean(batch_loss_val):.4f} | '
                      f'ABS_REL: {abs_rel:.4f} | RMSE: {mean_errors[1]:.4f} | '
                      f'DELTA1: {mean_errors[2]:.4f} | DELTA2: {mean_errors[3]:.4f} | DELTA3: {mean_errors[4]:.4f}')

                if do_vis and vis_data:
                    save_visualizations(vis_data, epoch, vis_dir, cfg.dataset.max_depth)
                    print(f'  Saved {len(vis_data)} visualizations for epoch {epoch}')

                if abs_rel < best_abs_rel:
                    best_abs_rel = abs_rel
                    state = {
                        'epoch': epoch,
                        'state_dict': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'best_abs_rel': best_abs_rel,
                    }
                    torch.save(state, os.path.join(path_check, 'best_model.pth'))
                    print(f'  >> Saved best model (ABS_REL: {best_abs_rel:.4f}) at epoch {epoch}')

        # ------- Save periodic checkpoint ------------
        if epoch % cfg.mode.saving_checkpoints == 0:
            state = {
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_abs_rel': best_abs_rel,
            }
            torch.save(state, os.path.join(path_check, 'checkpoint_' + str(epoch) + '.pth'))
            print(f'  Saved checkpoint at epoch {epoch}')

    print(f'\nTraining complete. Best ABS_REL: {best_abs_rel:.4f}')


if __name__ == '__main__':
    main()
