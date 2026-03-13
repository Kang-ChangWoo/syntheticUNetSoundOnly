"""
Training script for AudioDepthFOA V2: joint depth + SH Order-5 prediction
with hierarchical SH5-approximated depth guidance.

Key differences from V1:
- SH order 5 (36 coefficients) instead of order 1 (4 coefficients)
- Only the first 4 (FOA: W, Y, Z, X) are guided by GT
- Remaining 32 higher-order coefficients learn via histogram alignment
- DeepScaleShift with more dimensions (wider MLP, more layers)
- SH5 reconstruction before histogram comparison

The model takes binaural spectrogram (B, 2, F, T) and predicts:
  - pred_depth:  (B, 1, H, W)  depth map
  - pred_foa:    (B, 4)        FOA coefficients (guided)
  - pred_hoa:    (B, 32)       HOA coefficients (learned)
  - pred_sh:     (B, 36)       all SH coefficients
  - foa_latent:  (B, proj_dim) latent embedding

Hierarchical SH5 alignment (when hist_weight > 0):
  Level 1 — ambi_guide:   DeepScaleShift(pred_sh) → SH5 recon → match GT depth SH5
  Level 2 — depth_follow: pred depth → SH5 proj → follow aligned SH5 (detached)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dataloader.SoundSpaces_Dataset import SoundSpacesDataset

from models.audio_depth_foa_v2_model import AudioDepthFOAV2Generator
import torch.nn as nn

from utils.utils_criterion import compute_errors, DepthLoss
from utils.utils_foa_v2_criterion import FOAGuidedLoss, SH5HistogramAlignmentLoss, AudioDepthFOAV2Loss
from utils.utils_foa_v2 import extract_foa_target_from_energy_map, validate_foa_targets
from utils.utils_histogram import compare_maps, plot_histogram_overlay, plot_map_comparison

import time
import os
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import torch
from torch.utils.data import DataLoader

import hydra
from omegaconf import DictConfig


def get_base_model(model):
    """Unwrap DataParallel to access underlying model methods."""
    if isinstance(model, nn.DataParallel):
        return model.module
    return model


def compute_gt_depth_sh(model, gt_depth):
    """
    Compute SH5-approximated GT depth map as the alignment guide.

    Args:
        model: AudioDepthFOAV2Generator (possibly wrapped in DataParallel)
        gt_depth: (B, 1, H, W) ground-truth depth

    Returns:
        gt_depth_sh:        (B, 1, H, W) SH5 reconstruction of GT depth
        gt_depth_sh_coeffs: (B, 36) SH5 coefficients of GT depth
    """
    base = get_base_model(model)
    with torch.no_grad():
        gt_depth_sh_coeffs = base.project_depth_to_sh(gt_depth)
        gt_depth_sh = base.reconstruct_from_coeffs(gt_depth_sh_coeffs)
    return gt_depth_sh, gt_depth_sh_coeffs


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
    """Save 5-panel PNGs: GT RGB | GT Depth | Pred Depth | Spectrogram | FOA."""
    epoch_dir = os.path.join(vis_dir, f'epoch_{epoch:03d}')
    os.makedirs(epoch_dir, exist_ok=True)

    for i, item in enumerate(vis_data):
        fig, axes = plt.subplots(1, 5, figsize=(25, 5))

        # Panel 1: GT RGB
        gt_rgb = item['gt_rgb']
        if gt_rgb is not None:
            disp = (gt_rgb * 255).astype(np.uint8) if gt_rgb.max() <= 1.0 and gt_rgb.max() > 0 else gt_rgb
            axes[0].imshow(disp)
        else:
            axes[0].text(0.5, 0.5, 'No RGB', ha='center', va='center', transform=axes[0].transAxes)
        axes[0].set_title('GT RGB')
        axes[0].axis('off')

        # Panel 2: GT Depth
        gt_d = item['gt_depth']
        if gt_d.ndim == 3 and gt_d.shape[0] == 1:
            gt_d = gt_d[0]
        gt_masked = np.ma.masked_where(gt_d <= 0, gt_d)
        im1 = axes[1].imshow(gt_masked, cmap='plasma', vmin=0, vmax=max_depth)
        axes[1].set_title('GT Depth')
        axes[1].axis('off')
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

        # Panel 3: Pred Depth
        pred_d = item['pred_depth']
        if pred_d.ndim == 3 and pred_d.shape[0] == 1:
            pred_d = pred_d[0]
        im2 = axes[2].imshow(pred_d, cmap='plasma', vmin=0, vmax=max_depth)
        axes[2].set_title('Pred Depth')
        axes[2].axis('off')
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

        # Panel 4: Spectrogram
        inp = item['input']
        if inp.ndim == 3 and inp.shape[0] == 2:
            spec = np.log10(inp.mean(axis=0) + 1e-10)
        else:
            spec = np.log10(inp + 1e-10)
        axes[3].imshow(spec, cmap='magma', aspect='auto', origin='lower')
        axes[3].set_title('Spectrogram')
        axes[3].axis('off')

        # Panel 5: FOA bar chart (GT vs Pred — guided channels only)
        gt_foa = item.get('gt_foa')
        pred_foa = item.get('pred_foa')
        if gt_foa is not None and pred_foa is not None:
            labels = ['W', 'Y', 'Z', 'X']
            x_pos = np.arange(4)
            axes[4].bar(x_pos - 0.15, gt_foa, 0.3, label='GT', alpha=0.8)
            axes[4].bar(x_pos + 0.15, pred_foa, 0.3, label='Pred', alpha=0.8)
            axes[4].set_xticks(x_pos)
            axes[4].set_xticklabels(labels)
            axes[4].legend()
            axes[4].set_title('FOA Coeffs (guided)')
        else:
            axes[4].axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(epoch_dir, f'sample_{i:04d}.png'), dpi=150, bbox_inches='tight')
        plt.close()


def save_sh5_histogram_plots(vis_data, epoch, vis_dir):
    """
    Save SH5-based histogram comparison plots.

    SH order 5 reconstruction is done BEFORE histogram plotting,
    so the histograms compare SH5-reconstructed maps (higher freq detail).
    """
    hist_dir = os.path.join(vis_dir, f'epoch_{epoch:03d}', 'histograms_sh5')
    os.makedirs(hist_dir, exist_ok=True)

    for vi, item in enumerate(vis_data):
        if 'gt_depth_sh' not in item:
            continue

        # Level 1: energy_recon (aligned SH5) vs gt_depth_sh (SH5 of GT depth)
        if 'energy_recon' in item:
            r1 = compare_maps(item['energy_recon'], item['gt_depth_sh'])
            if r1['hist_energy'] is not None:
                plot_histogram_overlay(
                    r1['hist_energy'], r1['hist_depth'],
                    r1['edges'], r1['metrics'],
                    os.path.join(hist_dir, f'L1_ambi_guide_hist_{vi:04d}.png'),
                    title=f'L1 AmbiGuide SH5 | Ep{epoch} S{vi}',
                    label_energy="Energy (SH5 aligned)",
                    label_depth="Depth (SH5 approx)",
                )
                plot_map_comparison(
                    item['energy_recon'], item['gt_depth_sh'],
                    os.path.join(hist_dir, f'L1_ambi_guide_maps_{vi:04d}.png'),
                    title=f'L1 AmbiGuide SH5 | Ep{epoch} S{vi}',
                )

        # Level 2: pred_depth_sh vs energy_recon (aligned SH5)
        if 'pred_depth_sh' in item and 'energy_recon' in item:
            r2 = compare_maps(item['pred_depth_sh'], item['energy_recon'])
            if r2['hist_energy'] is not None:
                plot_histogram_overlay(
                    r2['hist_energy'], r2['hist_depth'],
                    r2['edges'], r2['metrics'],
                    os.path.join(hist_dir, f'L2_depth_follow_hist_{vi:04d}.png'),
                    title=f'L2 DepthFollow SH5 | Ep{epoch} S{vi}',
                    label_energy="Pred Depth (SH5)",
                    label_depth="Energy (SH5 aligned)",
                )
                plot_map_comparison(
                    item['pred_depth_sh'], item['energy_recon'],
                    os.path.join(hist_dir, f'L2_depth_follow_maps_{vi:04d}.png'),
                    title=f'L2 DepthFollow SH5 | Ep{epoch} S{vi}',
                )

    return hist_dir


def build_model(cfg):
    """Build AudioDepthFOA V2 model based on config."""
    num_downs = 7 if cfg.model.generator == 'unet_128' else 8
    proj_dim = getattr(cfg.model, 'proj_dim', 128)
    foa_dim = getattr(cfg.model, 'foa_dim', 4)
    sh_order = getattr(cfg.model, 'sh_order', 5)
    scale_shift_hidden = getattr(cfg.model, 'scale_shift_hidden', 256)
    scale_shift_layers = getattr(cfg.model, 'scale_shift_layers', 4)
    H_erp = int(cfg.dataset.images_size[0])
    W_erp = int(cfg.dataset.images_size[1])

    model = AudioDepthFOAV2Generator(
        cfg, input_nc=2, output_nc=1, num_downs=num_downs, ngf=64,
        use_dropout=False, proj_dim=proj_dim, foa_dim=foa_dim,
        sh_order=sh_order,
        scale_shift_hidden=scale_shift_hidden,
        scale_shift_layers=scale_shift_layers,
        H_erp=H_erp, W_erp=W_erp
    )
    return model


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    working_dir = os.getcwd()
    print(f"Project directory: {project_dir}")
    print(f"Working directory: {working_dir}")

    if cfg.mode.mode != 'train':
        raise Exception('This script is for training only.')

    # ------------ GPU config ------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_GPU = torch.cuda.device_count()
    print("{} {} device is used".format(n_GPU, device))

    batch_size = cfg.mode.batch_size
    sh_order = getattr(cfg.model, 'sh_order', 5)
    sh_dim = (sh_order + 1) ** 2
    print(f"SH order: {sh_order} ({sh_dim} coefficients, 4 guided + {sh_dim - 4} learned)")

    # ------------ Create dataset (use_ambisonic=True for FOA targets) -----------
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

    # ---------- Criterion ----------
    depth_criterion = DepthLoss(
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
    print(f'Depth loss: {depth_criterion}')

    foa_use_cosine = getattr(cfg.model, 'foa_use_cosine', True)
    foa_cosine_weight = getattr(cfg.model, 'foa_cosine_weight', 0.1)
    foa_criterion = FOAGuidedLoss(use_cosine=foa_use_cosine, cosine_weight=foa_cosine_weight).to(device)
    print(f'FOA loss (guided only): {foa_criterion}')

    depth_weight = getattr(cfg.model, 'depth_weight', 1.0)
    foa_weight = getattr(cfg.model, 'foa_weight', 0.1)
    latent_reg_weight = getattr(cfg.model, 'latent_reg_weight', 0.0)

    # SH5 histogram alignment loss
    hist_weight = getattr(cfg.model, 'hist_weight', 0.1)
    use_hist_align = hist_weight > 0
    hist_criterion = None
    if use_hist_align:
        hist_criterion = SH5HistogramAlignmentLoss(
            use_map_cosine=True, map_cosine_weight=0.5,
            use_coeff_cosine=True, coeff_cosine_weight=0.2,
        ).to(device)
        print(f'SH5 histogram alignment loss: {hist_criterion} (weight={hist_weight})')

    criterion = AudioDepthFOAV2Loss(
        depth_criterion=depth_criterion,
        foa_criterion=foa_criterion,
        depth_weight=depth_weight,
        foa_weight=foa_weight,
        hist_criterion=hist_criterion,
        hist_weight=hist_weight,
        latent_reg_weight=latent_reg_weight,
    ).to(device)
    print(f'Combined loss: {criterion}')

    # ---------- Optimizer ----------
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

    # ---------- Output directories ----------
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
        f.write(f"Input type: echoes (binaural spectrogram)\n")
        f.write(f"SH order: {sh_order} ({sh_dim} coefficients)\n")
        f.write(f"FOA guided: 4 channels (W, Y, Z, X)\n")
        f.write(f"HOA learned: {sh_dim - 4} channels (order 2-{sh_order})\n")
        f.write(f"DeepScaleShift hidden: {getattr(cfg.model, 'scale_shift_hidden', 256)}\n")
        f.write(f"DeepScaleShift layers: {getattr(cfg.model, 'scale_shift_layers', 4)}\n")
        f.write(f"Hist guide: hierarchical SH5 (L1: SH→GT depth SH5, L2: pred depth→SH5)\n")
        f.write(f"Learning rate: {learning_rate}\n")
        f.write(f"Optimizer: {cfg.mode.optimizer}\n")
        f.write(f"Generator: {cfg.model.generator}\n")
        f.write(f"Proj dim: {getattr(cfg.model, 'proj_dim', 128)}\n")
        f.write(f"FOA dim: {getattr(cfg.model, 'foa_dim', 4)}\n")
        f.write(f"Depth weight: {depth_weight}\n")
        f.write(f"FOA weight: {foa_weight}\n")
        f.write(f"FOA cosine: {foa_use_cosine} (w={foa_cosine_weight})\n")
        f.write(f"Hist weight: {hist_weight}\n")
        f.write(f"Latent reg: {latent_reg_weight}\n")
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

    # ---------- FOA freeze warmup ----------
    foa_freeze_epochs = getattr(cfg.model, 'foa_freeze_epochs', 0)
    if foa_freeze_epochs > 0:
        print(f'SH branch will be FROZEN for the first {foa_freeze_epochs} epochs (depth-only warmup)')

    def set_sh_branch_frozen(model, frozen: bool):
        """Freeze/unfreeze the SH branch (audio_proj, foa_head, hoa_head, scale_shift)."""
        base = get_base_model(model)
        for name in ('audio_proj', 'foa_head', 'hoa_head', 'scale_shift'):
            module = getattr(base, name, None)
            if module is not None:
                for p in module.parameters():
                    p.requires_grad = not frozen

    # ---------- Best model tracking ----------
    best_abs_rel = float('inf')

    if cfg.mode.validation:
        n_vis_samples = min(20, len(val_set))
        vis_indices = set(np.linspace(0, len(val_set) - 1, n_vis_samples, dtype=int).tolist())
        print(f'Selected {len(vis_indices)} fixed validation samples for visualization')

    dataset_dir = cfg.dataset.dataset_dir
    depth_type = cfg.dataset.depth_type
    target_h, target_w = int(cfg.dataset.images_size[0]), int(cfg.dataset.images_size[1])

    foa_validated = False  # validate FOA targets once

    for epoch in range(checkpoint_epoch, nb_epochs + 1):

        # --- FOA freeze warmup: freeze SH branch for first N epochs ---
        foa_frozen = foa_freeze_epochs > 0 and epoch <= foa_freeze_epochs
        if foa_freeze_epochs > 0:
            set_sh_branch_frozen(model, foa_frozen)
            if epoch == 1:
                print(f'  [Warmup] SH branch FROZEN — depth-only training')
            elif epoch == foa_freeze_epochs + 1:
                print(f'  [Warmup done] SH branch UNFROZEN — full multi-task training')

        # When SH is frozen, disable histogram alignment to avoid wasting compute
        use_hist_this_epoch = use_hist_align and not foa_frozen

        t0 = time.time()
        batch_loss = []
        batch_depth_loss = []
        batch_foa_loss = []
        batch_hist_loss = []
        batch_ambi_guide_loss = []
        batch_depth_follow_loss = []

        # ------ Training ---------
        model.train()

        for i, batch_data in enumerate(train_loader):
            audio, gtdepth, ambi = batch_data

            audio = audio.to(device)
            gtdepth = gtdepth.to(device)
            ambi = ambi.to(device)

            # Extract FOA target from energy maps: (B, 4, H, W) -> (B, 4)
            gt_foa = extract_foa_target_from_energy_map(ambi)

            # Validate FOA targets once at start
            if not foa_validated:
                validate_foa_targets(gt_foa)
                foa_validated = True
                print(f"FOA target stats — mean: {gt_foa.mean(0).cpu().numpy()}, "
                      f"std: {gt_foa.std(0).cpu().numpy()}, "
                      f"norm: {gt_foa.norm(dim=1).mean().item():.4f}")

            optimizer.zero_grad()

            outputs = model(audio, return_hist_maps=use_hist_this_epoch)

            # Compute SH5-approximated GT depth as hierarchical guide
            gt_depth_sh_map, gt_depth_sh_coeffs = None, None
            if use_hist_this_epoch:
                gt_depth_sh_map, gt_depth_sh_coeffs = compute_gt_depth_sh(model, gtdepth)

            if foa_frozen:
                # During warmup: depth-only loss
                loss = criterion.depth_criterion(outputs["pred_depth"], gtdepth) * criterion.depth_weight
                losses = {
                    "total": loss, "depth": loss / criterion.depth_weight,
                    "foa": torch.tensor(0.0), "hist_align": torch.tensor(0.0),
                    "ambi_guide": torch.tensor(0.0), "depth_follow": torch.tensor(0.0),
                }
            else:
                losses = criterion(outputs, gtdepth, gt_foa,
                                   gt_depth_sh=gt_depth_sh_map,
                                   gt_depth_sh_coeffs=gt_depth_sh_coeffs)
                loss = losses["total"]

            batch_loss.append(loss.item())
            batch_depth_loss.append(losses["depth"].item())
            batch_foa_loss.append(losses["foa"].item())
            if use_hist_this_epoch:
                batch_hist_loss.append(losses["hist_align"].item())
                batch_ambi_guide_loss.append(losses["ambi_guide"].item())
                batch_depth_follow_loss.append(losses["depth_follow"].item())

            loss.backward()
            optimizer.step()

            total_batches = len(train_loader)
            if (i + 1) % max(1, total_batches // 10) == 0 or (i + 1) == total_batches:
                progress = (i + 1) / total_batches * 100
                hist_str = ''
                if batch_hist_loss:
                    hist_str = (f' H:{np.mean(batch_hist_loss):.4f}'
                                f'(AG:{np.mean(batch_ambi_guide_loss):.4f}'
                                f' DF:{np.mean(batch_depth_follow_loss):.4f})')
                print(f'  Epoch {epoch} - {i+1}/{total_batches} ({progress:.0f}%) - '
                      f'Loss: {np.mean(batch_loss):.4f} '
                      f'(D:{np.mean(batch_depth_loss):.4f} F:{np.mean(batch_foa_loss):.4f}{hist_str})',
                      end='\r')

        epoch_time = time.time() - t0
        hist_str = ''
        if batch_hist_loss:
            hist_str = (f', Hist: {np.mean(batch_hist_loss):.4f}'
                        f' (AG:{np.mean(batch_ambi_guide_loss):.4f}'
                        f' DF:{np.mean(batch_depth_follow_loss):.4f})')
        print(f'Epoch [{epoch}/{nb_epochs}] '
              f'Loss: {np.mean(batch_loss):.4f} '
              f'(Depth: {np.mean(batch_depth_loss):.4f}, FOA: {np.mean(batch_foa_loss):.4f}{hist_str}) '
              f'Time: {epoch_time:.1f}s' + ' ' * 30)

        # ------- Validation ------------
        if cfg.mode.validation and epoch % getattr(cfg.mode, 'validation_iter', 1) == 0:
            model.eval()
            errors = []
            batch_loss_val = []
            batch_foa_loss_val = []
            batch_hist_loss_val = []
            batch_ambi_guide_val = []
            batch_depth_follow_val = []
            vis_data = []
            do_vis = (epoch % 5 == 0)

            with torch.no_grad():
                for batch_idx, batch_data_val in enumerate(val_loader):
                    audio_val, gtdepth_val, ambi_val = batch_data_val

                    audio_val = audio_val.to(device)
                    gtdepth_val = gtdepth_val.to(device)
                    ambi_val = ambi_val.to(device)

                    gt_foa_val = extract_foa_target_from_energy_map(ambi_val)

                    outputs_val = model(audio_val, return_hist_maps=use_hist_this_epoch)

                    # Compute SH5-approximated GT depth as hierarchical guide
                    gt_depth_sh_v, gt_depth_sh_coeffs_v = None, None
                    if use_hist_this_epoch:
                        gt_depth_sh_v, gt_depth_sh_coeffs_v = compute_gt_depth_sh(model, gtdepth_val)

                    if foa_frozen:
                        loss_v = criterion.depth_criterion(outputs_val["pred_depth"], gtdepth_val) * criterion.depth_weight
                        losses_val = {
                            "total": loss_v, "foa": torch.tensor(0.0),
                            "hist_align": torch.tensor(0.0),
                            "ambi_guide": torch.tensor(0.0), "depth_follow": torch.tensor(0.0),
                        }
                    else:
                        losses_val = criterion(outputs_val, gtdepth_val, gt_foa_val,
                                               gt_depth_sh=gt_depth_sh_v,
                                               gt_depth_sh_coeffs=gt_depth_sh_coeffs_v)
                    batch_loss_val.append(losses_val["total"].item())
                    batch_foa_loss_val.append(losses_val["foa"].item())
                    if use_hist_this_epoch:
                        batch_hist_loss_val.append(losses_val["hist_align"].item())
                        batch_ambi_guide_val.append(losses_val["ambi_guide"].item())
                        batch_depth_follow_val.append(losses_val["depth_follow"].item())

                    depth_pred_val = outputs_val["pred_depth"]
                    pred_foa_val = outputs_val["pred_foa"]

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
                            vis_item = {
                                'gt_rgb': gt_rgb,
                                'gt_depth': unscaledgt,
                                'pred_depth': unscaledpred,
                                'input': audio_val[idx].cpu().numpy(),
                                'gt_foa': gt_foa_val[idx].cpu().numpy(),
                                'pred_foa': pred_foa_val[idx].cpu().numpy(),
                            }
                            # Collect SH5 maps for histogram visualization
                            if use_hist_this_epoch and "depth_sh" in outputs_val:
                                vis_item['gt_depth_sh'] = gt_depth_sh_v[idx, 0].cpu().numpy()
                                vis_item['energy_recon'] = outputs_val["energy_recon_aligned"][idx, 0].cpu().numpy()
                                vis_item['pred_depth_sh'] = outputs_val["depth_sh"][idx, 0].cpu().numpy()
                            vis_data.append(vis_item)

                mean_errors = np.array(errors).mean(0)
                abs_rel = mean_errors[0]
                hist_val_str = ''
                if batch_hist_loss_val:
                    hist_val_str = (f', Hist: {np.mean(batch_hist_loss_val):.4f}'
                                    f' (AG:{np.mean(batch_ambi_guide_val):.4f}'
                                    f' DF:{np.mean(batch_depth_follow_val):.4f})')
                print(f'  Val Loss: {np.mean(batch_loss_val):.4f} '
                      f'(FOA: {np.mean(batch_foa_loss_val):.4f}{hist_val_str}) | '
                      f'ABS_REL: {abs_rel:.4f} | RMSE: {mean_errors[1]:.4f} | '
                      f'DELTA1: {mean_errors[2]:.4f} | DELTA2: {mean_errors[3]:.4f} | DELTA3: {mean_errors[4]:.4f}')

                if do_vis and vis_data:
                    save_visualizations(vis_data, epoch, vis_dir, cfg.dataset.max_depth)
                    # Save SH5-based histogram comparison plots
                    if use_hist_this_epoch:
                        save_sh5_histogram_plots(vis_data, epoch, vis_dir)
                        print(f'  Saved SH5 histogram comparisons for epoch {epoch}')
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
