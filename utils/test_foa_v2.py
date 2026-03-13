"""
Test script for AudioDepthFOA V2: joint depth + SH Order-5 prediction.

Evaluates depth metrics (ABS_REL, RMSE, delta1/2/3, log10, MAE) and
FOA metrics (L1, cosine similarity, direction error) on test/val split.

Key differences from V1:
- Uses AudioDepthFOAV2Generator with SH order 5 (36 coefficients)
- FOA metrics computed on guided channels (first 4) only
- SH5 reconstruction for histogram visualizations
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dataloader.SoundSpaces_Dataset import SoundSpacesDataset

from models.audio_depth_foa_v2_model import AudioDepthFOAV2Generator
import torch.nn as nn

from utils.utils_criterion import compute_errors
from utils.utils_foa_v2 import extract_foa_target_from_energy_map
from utils.utils_histogram import compare_maps, plot_histogram_overlay, plot_map_comparison

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import hydra
from omegaconf import DictConfig


def get_base_model(model):
    """Unwrap DataParallel to access underlying model methods."""
    if isinstance(model, nn.DataParallel):
        return model.module
    return model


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


def should_visualize(sample_index, vis_every):
    if vis_every == 0:
        return False
    if vis_every < 0:
        return True
    return sample_index % vis_every == 0


def save_five_panel(gt_rgb, gt_depth, pred_depth, spectrogram, gt_foa, pred_foa, save_path, max_depth, title=None):
    """Save 5-panel PNG: GT RGB | GT Depth | Pred Depth | Spectrogram | FOA bar chart."""
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))

    # Panel 1: GT RGB
    if gt_rgb is not None:
        disp = (gt_rgb * 255).astype(np.uint8) if gt_rgb.max() <= 1.0 and gt_rgb.max() > 0 else gt_rgb
        axes[0].imshow(disp)
    else:
        axes[0].text(0.5, 0.5, 'No RGB', ha='center', va='center', transform=axes[0].transAxes)
    axes[0].set_title('GT RGB')
    axes[0].axis('off')

    # Panel 2: GT Depth
    gt_masked = np.ma.masked_where(gt_depth <= 0, gt_depth)
    im1 = axes[1].imshow(gt_masked, cmap='plasma', vmin=0, vmax=max_depth)
    axes[1].set_title('GT Depth')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel 3: Pred Depth
    im2 = axes[2].imshow(pred_depth, cmap='plasma', vmin=0, vmax=max_depth)
    axes[2].set_title('Pred Depth')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    # Panel 4: Spectrogram
    if spectrogram is not None:
        axes[3].imshow(spectrogram, cmap='magma', aspect='auto', origin='lower')
        axes[3].set_title('Spectrogram')
    else:
        axes[3].text(0.5, 0.5, 'N/A', ha='center', va='center', transform=axes[3].transAxes)
        axes[3].set_title('Spectrogram')
    axes[3].axis('off')

    # Panel 5: FOA bar chart (GT vs Pred — guided channels only)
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

    if title:
        plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_sh5_histogram(model, audio, gt_depth, outputs, sample_idx, save_dir, max_depth):
    """
    Save SH5-based histogram comparison for a single sample.

    SH order 5 reconstruction is done BEFORE histogram plotting.
    """
    base = get_base_model(model)

    with torch.no_grad():
        outputs_hist = base(audio.unsqueeze(0), return_hist_maps=True)

        # GT depth -> SH5 projection
        # gt_depth may be (1, H, W) or (H, W); ensure final shape is (1, 1, H, W)
        gt_depth_t = torch.from_numpy(gt_depth).to(audio.device).float()
        while gt_depth_t.ndim < 4:
            gt_depth_t = gt_depth_t.unsqueeze(0)
        if max_depth > 0:
            gt_depth_t = gt_depth_t / max_depth  # normalize if needed
        gt_sh_coeffs = base.project_depth_to_sh(gt_depth_t)
        gt_sh_map = base.reconstruct_from_coeffs(gt_sh_coeffs)

        energy_recon = outputs_hist["energy_recon_aligned"][0, 0].cpu().numpy()
        depth_sh = outputs_hist["depth_sh"][0, 0].cpu().numpy()
        gt_sh_map_np = gt_sh_map[0, 0].cpu().numpy()

    os.makedirs(save_dir, exist_ok=True)

    # Level 1: aligned SH5 energy vs GT depth SH5
    r1 = compare_maps(energy_recon, gt_sh_map_np)
    if r1['hist_energy'] is not None:
        plot_histogram_overlay(
            r1['hist_energy'], r1['hist_depth'],
            r1['edges'], r1['metrics'],
            os.path.join(save_dir, f'L1_ambi_guide_hist_{sample_idx:05d}.png'),
            title=f'L1 AmbiGuide SH5 | S{sample_idx}',
            label_energy="Energy (SH5 aligned)",
            label_depth="GT Depth (SH5 approx)",
        )
        plot_map_comparison(
            energy_recon, gt_sh_map_np,
            os.path.join(save_dir, f'L1_ambi_guide_maps_{sample_idx:05d}.png'),
            title=f'L1 AmbiGuide SH5 | S{sample_idx}',
        )

    # Level 2: pred depth SH5 vs aligned SH5 energy
    r2 = compare_maps(depth_sh, energy_recon)
    if r2['hist_energy'] is not None:
        plot_histogram_overlay(
            r2['hist_energy'], r2['hist_depth'],
            r2['edges'], r2['metrics'],
            os.path.join(save_dir, f'L2_depth_follow_hist_{sample_idx:05d}.png'),
            title=f'L2 DepthFollow SH5 | S{sample_idx}',
            label_energy="Pred Depth (SH5)",
            label_depth="Energy (SH5 aligned)",
        )
        plot_map_comparison(
            depth_sh, energy_recon,
            os.path.join(save_dir, f'L2_depth_follow_maps_{sample_idx:05d}.png'),
            title=f'L2 DepthFollow SH5 | S{sample_idx}',
        )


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


def compute_foa_errors(gt_foa, pred_foa):
    """
    Compute FOA evaluation metrics (guided channels only).

    Args:
        gt_foa:   (4,) numpy array
        pred_foa: (4,) numpy array
    Returns:
        dict with keys: foa_l1, foa_cosine, foa_dir_cosine
    """
    foa_l1 = np.abs(gt_foa - pred_foa).mean()

    # Cosine similarity (full 4-channel)
    dot = np.dot(gt_foa, pred_foa)
    norm_gt = np.linalg.norm(gt_foa) + 1e-8
    norm_pred = np.linalg.norm(pred_foa) + 1e-8
    foa_cosine = dot / (norm_gt * norm_pred)

    # Direction-only cosine (Y, Z, X = channels 1, 2, 3)
    gt_dir = gt_foa[1:]
    pred_dir = pred_foa[1:]
    dot_dir = np.dot(gt_dir, pred_dir)
    norm_gt_dir = np.linalg.norm(gt_dir) + 1e-8
    norm_pred_dir = np.linalg.norm(pred_dir) + 1e-8
    foa_dir_cosine = dot_dir / (norm_gt_dir * norm_pred_dir)

    return {
        'foa_l1': float(foa_l1),
        'foa_cosine': float(foa_cosine),
        'foa_dir_cosine': float(foa_dir_cosine),
    }


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg):
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    working_dir = os.getcwd()
    print(f"Project directory: {project_dir}")
    print(f"Working directory: {working_dir}")

    if cfg.mode.mode != 'test':
        raise Exception('This script is for test only. Please run train_foa_v2.py for training')

    # ------------ GPU config ------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_GPU = torch.cuda.device_count()
    print("{} {} device is used".format(n_GPU, device))

    batch_size = cfg.mode.batch_size
    sh_order = getattr(cfg.model, 'sh_order', 5)
    sh_dim = (sh_order + 1) ** 2
    print(f"SH order: {sh_order} ({sh_dim} coefficients, 4 guided + {sh_dim - 4} learned)")

    # ------------ Create dataset -----------
    eval_on = getattr(cfg.mode, 'eval_on', 'test')
    if eval_on == 'val':
        eval_set = SoundSpacesDataset(cfg, split='val')
    else:
        eval_set = SoundSpacesDataset(cfg, split='test')

    print(f'Eval Dataset of {len(eval_set)} instances')
    eval_loader = DataLoader(eval_set, batch_size=batch_size, shuffle=False, num_workers=cfg.mode.num_threads)

    # ---------- Load Model ----------
    model = build_model(cfg)
    if n_GPU > 0:
        model = model.cuda()
        model = nn.DataParallel(model, list(range(n_GPU)))
    print('Network used:', cfg.model.name)

    # ---------- Construct experiment name ----------
    train_bs = getattr(cfg.mode, 'train_batch_size', cfg.mode.batch_size)
    if hasattr(cfg.mode, 'experiment_name_full') and cfg.mode.experiment_name_full:
        experiment_name = cfg.mode.experiment_name_full
    else:
        experiment_name = (cfg.model.generator + '_' + cfg.dataset.name + '_'
                           + 'BS' + str(train_bs) + '_'
                           + 'Lr' + str(cfg.mode.learning_rate) + '_'
                           + cfg.mode.optimizer + '_' + cfg.mode.experiment_name)

    # ---------- Load checkpoint ----------
    load_epoch = cfg.mode.checkpoints
    if load_epoch is None or str(load_epoch) == 'best':
        ckpt_path = os.path.join(project_dir, 'checkpoints', experiment_name, 'best_model.pth')
        print(f'Loading best model from: {ckpt_path}')
    else:
        ckpt_path = os.path.join(project_dir, 'checkpoints', experiment_name, 'checkpoint_' + str(load_epoch) + '.pth')
        print(f'Loading checkpoint from: {ckpt_path}')

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    state_dict = checkpoint["state_dict"]
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        new_state_dict = {(k[len('module.'):] if k.startswith('module.') else k): v
                          for k, v in state_dict.items()}
        model.load_state_dict(new_state_dict)
        print('Loaded checkpoint after stripping DataParallel module. prefix')

    print(f'Loaded model from epoch {checkpoint["epoch"]} (ABS_REL: {checkpoint.get("best_abs_rel", "N/A")})')

    # ------ Eval ---------
    model.eval()

    vis_every = getattr(cfg.mode, 'vis_every', 100)
    hist_every = getattr(cfg.mode, 'hist_every', 500)
    max_depth = cfg.dataset.max_depth
    dataset_dir = cfg.dataset.dataset_dir
    depth_type = cfg.dataset.depth_type
    target_h, target_w = int(cfg.dataset.images_size[0]), int(cfg.dataset.images_size[1])

    vis_dir = os.path.join(project_dir, 'outputs', experiment_name, 'visualizations', eval_on)
    hist_dir = os.path.join(project_dir, 'outputs', experiment_name, 'visualizations', eval_on, 'histograms_sh5')
    if vis_every != 0:
        os.makedirs(vis_dir, exist_ok=True)
        print(f'Visualizations will be saved to: {vis_dir}')
    print(f'vis_every={vis_every} (0=skip, -1=all, N=every Nth)')
    print(f'hist_every={hist_every} (SH5 histogram plots)')

    depth_errors = []
    foa_errors_list = []
    vis_count = 0
    hist_count = 0

    with torch.no_grad():

        for batch_idx, batch_data in enumerate(eval_loader):
            audio, depthgt, ambi = batch_data

            audio = audio.to(device)
            depthgt = depthgt.to(device)
            ambi = ambi.to(device)

            gt_foa_batch = extract_foa_target_from_energy_map(ambi)  # (B, 4)

            outputs = model(audio)
            depth_pred = outputs["pred_depth"]
            pred_foa_batch = outputs["pred_foa"]

            for idx in range(depth_pred.shape[0]):
                dataset_idx = batch_idx * batch_size + idx
                if dataset_idx >= len(eval_set.samples):
                    break
                scene_id, step_idx = eval_set.samples[dataset_idx]

                # Depth errors
                if cfg.dataset.depth_norm:
                    unscaledgt = depthgt[idx].detach().cpu().numpy() * max_depth
                    unscaledpred = depth_pred[idx].detach().cpu().numpy() * max_depth
                else:
                    unscaledgt = depthgt[idx].detach().cpu().numpy()
                    unscaledpred = depth_pred[idx].detach().cpu().numpy()

                abs_rel, rmse, a1, a2, a3, log_10, mae = compute_errors(unscaledgt, unscaledpred)
                depth_errors.append((abs_rel, rmse, a1, a2, a3, log_10, mae))

                # FOA errors (guided channels only)
                gt_foa_np = gt_foa_batch[idx].cpu().numpy()
                pred_foa_np = pred_foa_batch[idx].cpu().numpy()
                foa_errs = compute_foa_errors(gt_foa_np, pred_foa_np)
                foa_errors_list.append(foa_errs)

                # Visualization
                if should_visualize(dataset_idx, vis_every):
                    gt_2d = unscaledgt[0] if unscaledgt.ndim == 3 and unscaledgt.shape[0] == 1 else unscaledgt
                    pred_2d = unscaledpred[0] if unscaledpred.ndim == 3 and unscaledpred.shape[0] == 1 else unscaledpred

                    gt_rgb = load_gt_rgb(dataset_dir, scene_id, step_idx, depth_type, target_h, target_w)

                    input_np = audio[idx].cpu().numpy()
                    if input_np.ndim == 3 and input_np.shape[0] == 2:
                        spec = np.log10(input_np.mean(axis=0) + 1e-10)
                    else:
                        spec = np.log10(input_np + 1e-10)

                    save_path = os.path.join(vis_dir, f'vis_{dataset_idx:05d}_{scene_id}_{step_idx}.png')
                    title = f'{scene_id} | idx={step_idx} | sample {dataset_idx}'
                    save_five_panel(gt_rgb, gt_2d, pred_2d, spec, gt_foa_np, pred_foa_np,
                                    save_path, max_depth, title)
                    vis_count += 1

                # SH5 histogram plots
                if should_visualize(dataset_idx, hist_every):
                    save_sh5_histogram(
                        model, audio[idx], unscaledgt, outputs,
                        dataset_idx, hist_dir, max_depth
                    )
                    hist_count += 1

            if (batch_idx + 1) % 10 == 0:
                total = min((batch_idx + 1) * batch_size, len(eval_set))
                print(f'Processed {batch_idx + 1}/{len(eval_loader)} batches, {total} samples, '
                      f'{vis_count} vis, {hist_count} histograms')

        # ---- Depth metrics ----
        depth_errors_np = np.array(depth_errors)
        mean_depth = depth_errors_np.mean(0)

        # ---- FOA metrics (guided channels) ----
        foa_l1_all = np.array([e['foa_l1'] for e in foa_errors_list])
        foa_cos_all = np.array([e['foa_cosine'] for e in foa_errors_list])
        foa_dir_cos_all = np.array([e['foa_dir_cosine'] for e in foa_errors_list])

        print('\n' + '=' * 60)
        print('Test Results — Depth Metrics')
        print('=' * 60)
        print('ABS_REL: {:.4f}'.format(mean_depth[0]))
        print('RMSE:    {:.4f}'.format(mean_depth[1]))
        print('Delta1:  {:.4f}'.format(mean_depth[2]))
        print('Delta2:  {:.4f}'.format(mean_depth[3]))
        print('Delta3:  {:.4f}'.format(mean_depth[4]))
        print('Log10:   {:.4f}'.format(mean_depth[5]))
        print('MAE:     {:.4f}'.format(mean_depth[6]))
        print('=' * 60)
        print(f'Test Results — FOA Metrics (guided channels, SH order {sh_order})')
        print('=' * 60)
        print('FOA L1:          {:.4f}'.format(foa_l1_all.mean()))
        print('FOA Cosine:      {:.4f}'.format(foa_cos_all.mean()))
        print('FOA Dir Cosine:  {:.4f}'.format(foa_dir_cos_all.mean()))
        print('=' * 60)

    # Save evaluation statistics
    d = {
        'abs_rel': depth_errors_np[:, 0].tolist(),
        'rmse': depth_errors_np[:, 1].tolist(),
        'delta1': depth_errors_np[:, 2].tolist(),
        'delta2': depth_errors_np[:, 3].tolist(),
        'delta3': depth_errors_np[:, 4].tolist(),
        'log10': depth_errors_np[:, 5].tolist(),
        'mae': depth_errors_np[:, 6].tolist(),
        'foa_l1': foa_l1_all.tolist(),
        'foa_cosine': foa_cos_all.tolist(),
        'foa_dir_cosine': foa_dir_cos_all.tolist(),
    }
    stats_df = pd.DataFrame(data=d)

    stat_dir = cfg.mode.stat_dir
    if not os.path.isabs(stat_dir):
        stat_dir = os.path.join(project_dir, stat_dir)
    stats_dir = os.path.normpath(os.path.join(stat_dir, cfg.dataset.name, eval_on))
    os.makedirs(stats_dir, exist_ok=True)

    load_str = str(cfg.mode.checkpoints) if cfg.mode.checkpoints else 'best'
    stats_path = os.path.join(stats_dir,
        f'stats_on_{cfg.dataset.name}_{eval_on}_set_{experiment_name}_epoch_{load_str}.pkl')
    stats_df.to_pickle(stats_path)

    print(f'Statistics saved to: {stats_path}')
    if vis_every != 0:
        print(f'{vis_count} visualizations saved to: {vis_dir}')
    if hist_count > 0:
        print(f'{hist_count} SH5 histogram plots saved to: {hist_dir}')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        print("Exception happened during test")
