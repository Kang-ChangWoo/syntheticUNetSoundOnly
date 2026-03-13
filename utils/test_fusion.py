import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dataloader.SoundSpaces_Dataset import SoundSpacesDataset

from models.film_fusion_model import FiLMFusionUNet
from models.crossattn_fusion_model import CrossAttnFusionUNet
from models.crossattn_fusion_model_v2 import CrossAttnFusionUNet as CrossAttnFusionUNetV2
from models.crossattn_fusion_model_v3 import DepthLowPlusResidualUNet as CrossAttnFusionUNetV3
from models.mapstack_fusion_model import MapStackFusionUNet
import torch.nn as nn

from utils.utils_criterion import compute_errors

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import torch
from torch.utils.data import DataLoader

import hydra
from omegaconf import DictConfig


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


def save_four_panel(gt_rgb, gt_depth, pred_depth, spectrogram, save_path, max_depth, title=None):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    if gt_rgb is not None:
        disp = (gt_rgb * 255).astype(np.uint8) if gt_rgb.max() <= 1.0 and gt_rgb.max() > 0 else gt_rgb
        axes[0].imshow(disp)
    else:
        axes[0].text(0.5, 0.5, 'No RGB', ha='center', va='center', transform=axes[0].transAxes)
    axes[0].set_title('GT RGB')
    axes[0].axis('off')

    gt_masked = np.ma.masked_where(gt_depth <= 0, gt_depth)
    im1 = axes[1].imshow(gt_masked, cmap='plasma', vmin=0, vmax=max_depth)
    axes[1].set_title('GT Depth')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(pred_depth, cmap='plasma', vmin=0, vmax=max_depth)
    axes[2].set_title('Pred Depth')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    if spectrogram is not None:
        axes[3].imshow(spectrogram, cmap='magma', aspect='auto', origin='lower')
        axes[3].set_title('Spectrogram')
    else:
        axes[3].text(0.5, 0.5, 'N/A', ha='center', va='center', transform=axes[3].transAxes)
        axes[3].set_title('Spectrogram')
    axes[3].axis('off')

    if title:
        plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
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
def main(cfg):
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    working_dir = os.getcwd()
    print(f"Project directory: {project_dir}")
    print(f"Working directory: {working_dir}")

    if cfg.mode.mode != 'test':
        raise Exception('This script is for test only. Please run train_fusion.py for training')

    # ------------ GPU config ------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    n_GPU = torch.cuda.device_count()
    print("{} {} device is used".format(n_GPU, device))

    batch_size = cfg.mode.batch_size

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

    criterion = nn.L1Loss().to(device)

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
    max_depth = cfg.dataset.max_depth
    dataset_dir = cfg.dataset.dataset_dir
    depth_type = cfg.dataset.depth_type
    target_h, target_w = int(cfg.dataset.images_size[0]), int(cfg.dataset.images_size[1])

    vis_dir = os.path.join(project_dir, 'outputs', experiment_name, 'visualizations', eval_on)
    if vis_every != 0:
        os.makedirs(vis_dir, exist_ok=True)
        print(f'Visualizations will be saved to: {vis_dir}')
    print(f'vis_every={vis_every} (0=skip, -1=all, N=every Nth)')

    loss_list = []
    errors = []
    vis_count = 0

    with torch.no_grad():

        for batch_idx, batch_data in enumerate(eval_loader):
            audio, depthgt, ambi = batch_data

            audio = audio.to(device)
            depthgt = depthgt.to(device)
            ambi = ambi.to(device)

            depth_pred = model(audio, ambi)

            loss_test = criterion(depth_pred[depthgt != 0], depthgt[depthgt != 0])
            loss_list.append(loss_test.cpu().item())

            for idx in range(depth_pred.shape[0]):
                dataset_idx = batch_idx * batch_size + idx
                if dataset_idx >= len(eval_set.samples):
                    break
                scene_id, step_idx = eval_set.samples[dataset_idx]

                if cfg.dataset.depth_norm:
                    unscaledgt = depthgt[idx].detach().cpu().numpy() * max_depth
                    unscaledpred = depth_pred[idx].detach().cpu().numpy() * max_depth
                else:
                    unscaledgt = depthgt[idx].detach().cpu().numpy()
                    unscaledpred = depth_pred[idx].detach().cpu().numpy()

                abs_rel, rmse, a1, a2, a3, log_10, mae = compute_errors(unscaledgt, unscaledpred)
                errors.append((abs_rel, rmse, a1, a2, a3, log_10, mae))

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
                    save_four_panel(gt_rgb, gt_2d, pred_2d, spec, save_path, max_depth, title)
                    vis_count += 1

            if (batch_idx + 1) % 10 == 0:
                total = min((batch_idx + 1) * batch_size, len(eval_set))
                print(f'Processed {batch_idx + 1}/{len(eval_loader)} batches, {total} samples, {vis_count} vis')

        errors_np = np.array(errors)
        mean_errors = errors_np.mean(0)

        print('\n' + '=' * 50)
        print('Test Results:')
        print('=' * 50)
        print('ABS_REL: {:.4f}'.format(mean_errors[0]))
        print('RMSE:    {:.4f}'.format(mean_errors[1]))
        print('Delta1:  {:.4f}'.format(mean_errors[2]))
        print('Delta2:  {:.4f}'.format(mean_errors[3]))
        print('Delta3:  {:.4f}'.format(mean_errors[4]))
        print('Log10:   {:.4f}'.format(mean_errors[5]))
        print('MAE:     {:.4f}'.format(mean_errors[6]))
        print('=' * 50)

    # Save evaluation statistics
    d = {
        'abs_rel': errors_np[:, 0].tolist(),
        'rmse': errors_np[:, 1].tolist(),
        'delta1': errors_np[:, 2].tolist(),
        'delta2': errors_np[:, 3].tolist(),
        'delta3': errors_np[:, 4].tolist(),
        'log10': errors_np[:, 5].tolist(),
        'mae': errors_np[:, 6].tolist(),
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


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        print("Exception happened during test")
