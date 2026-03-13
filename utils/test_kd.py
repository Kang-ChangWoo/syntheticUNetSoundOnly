"""
Test script for SH-Bridge KD model.
Tests both audio and visual branches, reports metrics for each.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dataloader.SoundSpaces_KD_Dataset import SoundSpacesKDDataset
from models.kd_sh_bridge_model import SHDistillFramework
from utils.utils_criterion import compute_errors

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import hydra
from omegaconf import DictConfig


def save_five_panel(rgb, gt_depth, pred_a, pred_v, spec, save_path, max_depth, title=None):
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))

    axes[0].imshow((rgb * 255).astype(np.uint8) if rgb.max() <= 1.0 else rgb)
    axes[0].set_title('ERP RGB')
    axes[0].axis('off')

    gt_masked = np.ma.masked_where(gt_depth <= 0, gt_depth)
    im1 = axes[1].imshow(gt_masked, cmap='plasma', vmin=0, vmax=max_depth)
    axes[1].set_title('GT Depth')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(pred_a, cmap='plasma', vmin=0, vmax=max_depth)
    axes[2].set_title('Audio Depth')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    im3 = axes[3].imshow(pred_v, cmap='plasma', vmin=0, vmax=max_depth)
    axes[3].set_title('Visual Depth')
    axes[3].axis('off')
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    if spec.ndim == 3 and spec.shape[0] == 2:
        spec = np.log10(spec.mean(axis=0) + 1e-10)
    else:
        spec = np.log10(spec + 1e-10)
    axes[4].imshow(spec, cmap='magma', aspect='auto', origin='lower')
    axes[4].set_title('Spectrogram')
    axes[4].axis('off')

    if title:
        plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg):
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(f"Project directory: {project_dir}")

    if cfg.mode.mode != 'test':
        raise Exception('This script is for test only.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_GPU = torch.cuda.device_count()
    print(f"{n_GPU} {device} device is used")

    batch_size = cfg.mode.batch_size

    eval_on = getattr(cfg.mode, 'eval_on', 'test')
    eval_set = SoundSpacesKDDataset(cfg, split=eval_on)
    eval_loader = DataLoader(eval_set, batch_size=batch_size,
                             shuffle=False, num_workers=cfg.mode.num_threads)
    print(f'Eval Dataset of {len(eval_set)} instances')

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

    # ---- Experiment name ----
    train_bs = getattr(cfg.mode, 'train_batch_size', batch_size)
    experiment_name = (cfg.model.generator + '_' + cfg.dataset.name + '_'
                       + 'BS' + str(train_bs) + '_'
                       + 'Lr' + str(cfg.mode.learning_rate) + '_'
                       + cfg.mode.optimizer + '_' + cfg.mode.experiment_name)

    # ---- Load checkpoint ----
    load_epoch = cfg.mode.checkpoints
    if load_epoch is None or str(load_epoch) == 'best':
        ckpt_path = os.path.join(project_dir, 'checkpoints', experiment_name, 'best_model.pth')
    else:
        ckpt_path = os.path.join(project_dir, 'checkpoints', experiment_name,
                                 f'checkpoint_{load_epoch}.pth')
    print(f'Loading: {ckpt_path}')

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["state_dict"]
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        new_sd = {(k[len('module.'):] if k.startswith('module.') else k): v
                  for k, v in state_dict.items()}
        model.load_state_dict(new_sd)
    print(f'Loaded epoch {ckpt["epoch"]} (ABS_REL: {ckpt.get("best_abs_rel", "N/A")})')

    model.eval()

    vis_every = getattr(cfg.mode, 'vis_every', 100)
    max_depth = cfg.dataset.max_depth
    vis_dir = os.path.join(project_dir, 'outputs', experiment_name, 'visualizations', eval_on)
    if vis_every != 0:
        os.makedirs(vis_dir, exist_ok=True)

    errors_a, errors_v = [], []
    vis_count = 0

    with torch.no_grad():
        for batch_idx, (audio, rgb, depthgt) in enumerate(eval_loader):
            audio = audio.to(device)
            rgb = rgb.to(device)
            depthgt = depthgt.to(device)

            depth_a, depth_v = model(audio, rgb, return_aux=False)

            for idx in range(depth_a.shape[0]):
                ds_idx = batch_idx * batch_size + idx
                if ds_idx >= len(eval_set.samples):
                    break

                if cfg.dataset.depth_norm:
                    ug = depthgt[idx].cpu().numpy() * max_depth
                    up_a = depth_a[idx].cpu().numpy() * max_depth
                    up_v = depth_v[idx].cpu().numpy() * max_depth
                else:
                    ug = depthgt[idx].cpu().numpy()
                    up_a = depth_a[idx].cpu().numpy()
                    up_v = depth_v[idx].cpu().numpy()

                errors_a.append(compute_errors(ug, up_a))
                errors_v.append(compute_errors(ug, up_v))

                should_vis = (vis_every != 0 and
                              (vis_every < 0 or ds_idx % vis_every == 0))
                if should_vis:
                    scene_id, step_idx = eval_set.samples[ds_idx]
                    gt_2d = ug[0] if ug.ndim == 3 else ug
                    pa_2d = up_a[0] if up_a.ndim == 3 else up_a
                    pv_2d = up_v[0] if up_v.ndim == 3 else up_v
                    rgb_np = rgb[idx].cpu().numpy().transpose(1, 2, 0)
                    spec_np = audio[idx].cpu().numpy()

                    path = os.path.join(vis_dir, f'vis_{ds_idx:05d}_{scene_id}_{step_idx}.png')
                    save_five_panel(rgb_np, gt_2d, pa_2d, pv_2d, spec_np,
                                    path, max_depth,
                                    title=f'{scene_id} | idx={step_idx}')
                    vis_count += 1

            if (batch_idx + 1) % 10 == 0:
                total = min((batch_idx + 1) * batch_size, len(eval_set))
                print(f'Processed {batch_idx+1}/{len(eval_loader)} batches, '
                      f'{total} samples, {vis_count} vis')

    ea = np.array(errors_a)
    ev = np.array(errors_v)
    ma = ea.mean(0)
    mv = ev.mean(0)

    print('\n' + '=' * 50)
    print('Test Results (Audio Branch — primary):')
    print('=' * 50)
    print('ABS_REL: {:.4f}'.format(ma[0]))
    print('RMSE:    {:.4f}'.format(ma[1]))
    print('Delta1:  {:.4f}'.format(ma[2]))
    print('Delta2:  {:.4f}'.format(ma[3]))
    print('Delta3:  {:.4f}'.format(ma[4]))
    print('Log10:   {:.4f}'.format(ma[5]))
    print('MAE:     {:.4f}'.format(ma[6]))
    print('=' * 50)
    print('Visual Branch (ref): ABS_REL={:.4f} RMSE={:.4f} D1={:.4f}'.format(
          mv[0], mv[1], mv[2]))
    print('=' * 50)

    # Save stats
    stat_dir = cfg.mode.stat_dir
    if not os.path.isabs(stat_dir):
        stat_dir = os.path.join(project_dir, stat_dir)
    stats_dir = os.path.normpath(os.path.join(stat_dir, cfg.dataset.name, eval_on))
    os.makedirs(stats_dir, exist_ok=True)

    load_str = str(cfg.mode.checkpoints) if cfg.mode.checkpoints else 'best'
    for tag, errs in [('audio', ea), ('visual', ev)]:
        d = {
            'abs_rel': errs[:, 0].tolist(), 'rmse': errs[:, 1].tolist(),
            'delta1': errs[:, 2].tolist(), 'delta2': errs[:, 3].tolist(),
            'delta3': errs[:, 4].tolist(), 'log10': errs[:, 5].tolist(),
            'mae': errs[:, 6].tolist(),
        }
        path = os.path.join(stats_dir,
            f'stats_{tag}_{experiment_name}_epoch_{load_str}.pkl')
        pd.DataFrame(d).to_pickle(path)
        print(f'{tag} stats saved: {path}')

    if vis_every != 0:
        print(f'{vis_count} visualizations saved to: {vis_dir}')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
