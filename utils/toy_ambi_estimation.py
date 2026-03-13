"""
Toy example: estimate ambisonic (FOA) SH parameters from binaural echoes.

Prediction target: (4, 1) per step — 4 SH coefficients (ACN: W, Y, Z, X).
At inference the predictions accumulate over T steps -> (4, T).

The ground-truth SH coefficients are the RMS energy per FOA channel,
computed from the raw ambi1 signal.

Usage:
  # Train
  python toy_ambi_estimation.py

  # Test (accumulate predictions)
  python toy_ambi_estimation.py --test --checkpoint best_model.pth
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import time
import json
import argparse
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader


# ==========================================
# Simplified Dataset
# ==========================================

def get_scene_split(dataset_dir, split_ratio=(0.8, 0.1, 0.1), seed=42):
    scenes = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])
    rng = np.random.RandomState(seed)
    rng.shuffle(scenes)
    n = len(scenes)
    n_train = int(n * split_ratio[0])
    n_val = int(n * split_ratio[1])
    return {
        'train': sorted(scenes[:n_train]),
        'val': sorted(scenes[n_train:n_train + n_val]),
        'test': sorted(scenes[n_train + n_val:]),
    }


class AmbiEstimationDataset(Dataset):
    """Binaural echoes -> FOA SH coefficients (4,).

    GT label: RMS energy per FOA channel = sqrt(mean(a_q^2)) for q in [0..3].
    This gives a compact (4,) target representing the spatial energy distribution.
    """

    def __init__(self, dataset_dir, split='train', stride=4,
                 spec_size=(256, 512), max_audio_depth=20.0):
        self.dataset_dir = dataset_dir
        self.spec_size = tuple(int(x) for x in spec_size)
        self.max_audio_depth = max_audio_depth

        scene_split = get_scene_split(dataset_dir)
        self.scenes = scene_split[split]

        # Build sample list: pick every stride-th frame (base view only)
        self.samples = []
        for scene in self.scenes:
            audio_dir = os.path.join(dataset_dir, scene, 'audio_wav')
            ambi_dir = os.path.join(dataset_dir, scene, 'ambi1_npy')
            if not os.path.isdir(audio_dir) or not os.path.isdir(ambi_dir):
                continue

            audio_files = sorted([
                f for f in os.listdir(audio_dir) if f.endswith('.wav')
            ])
            for af in audio_files:
                idx_str = af.replace('audio_', '').replace('.wav', '')
                idx_int = int(idx_str)
                if idx_int % stride != 0:
                    continue
                ambi_path = os.path.join(ambi_dir, f'ambi1_{idx_str}.npy')
                if not os.path.exists(ambi_path):
                    continue
                self.samples.append((scene, idx_str))

        print(f"[{split}] {len(self.samples)} samples from {len(self.scenes)} scenes "
              f"(stride={stride})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        scene, sample_idx = self.samples[idx]

        # --- Binaural echoes -> spectrogram ---
        audio_path = os.path.join(
            self.dataset_dir, scene, 'audio_wav', f'audio_{sample_idx}.wav'
        )
        waveform, sr = torchaudio.load(audio_path)  # (2, N)
        waveform = waveform.clone()

        # Cut to 20m round-trip
        cut = int((2 * self.max_audio_depth / 340) * sr)
        waveform = waveform[:, :cut]

        spec_transform = T.Spectrogram(
            n_fft=512, win_length=400, hop_length=160, power=1.0,
        )
        spec = spec_transform(waveform)  # (2, F, T_spec)

        # Resize to fixed size
        spec = F.interpolate(
            spec.unsqueeze(0), size=self.spec_size, mode='nearest'
        ).squeeze(0)  # (2, H, W)

        # --- GT: FOA SH coefficients (RMS per channel) ---
        ambi_path = os.path.join(
            self.dataset_dir, scene, 'ambi1_npy', f'ambi1_{sample_idx}.npy'
        )
        ambi = np.load(ambi_path).astype(np.float32)  # (4, N_samples)
        rms_coeffs = np.sqrt(np.mean(ambi ** 2, axis=1))  # (4,)

        # Log-scale normalization (makes training easier, values are small)
        rms_coeffs = np.log1p(rms_coeffs)

        gt_coeffs = torch.from_numpy(rms_coeffs)  # (4,)

        return spec.contiguous(), gt_coeffs.contiguous()


# ==========================================
# Model: Simple encoder -> 4 SH coefficients
# ==========================================

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )
    def forward(self, x):
        return self.net(x)


class AmbiSHEstimator(nn.Module):
    """Predict (4,) SH coefficients from binaural spectrogram.

    Architecture: simple conv encoder + global pool + FC head.
    """

    def __init__(self, input_nc=2, base_ch=32, sh_dim=4):
        super().__init__()
        self.encoder = nn.Sequential(
            ConvBlock(input_nc, base_ch),        # (B, 32, H, W)
            nn.MaxPool2d(2),
            ConvBlock(base_ch, base_ch * 2),     # (B, 64, H/2, W/2)
            nn.MaxPool2d(2),
            ConvBlock(base_ch * 2, base_ch * 4), # (B, 128, H/4, W/4)
            nn.MaxPool2d(2),
            ConvBlock(base_ch * 4, base_ch * 8), # (B, 256, H/8, W/8)
            nn.AdaptiveAvgPool2d(1),              # (B, 256, 1, 1)
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(base_ch * 8, base_ch * 4),
            nn.ReLU(inplace=True),
            nn.Linear(base_ch * 4, sh_dim),       # (B, 4)
        )

    def forward(self, spec):
        feat = self.encoder(spec)
        coeffs = self.head(feat)  # (B, 4)
        return coeffs


# ==========================================
# Accumulated inference
# ==========================================

@torch.no_grad()
def accumulate_predictions(model, dataloader, device):
    """Run inference on all samples and accumulate predictions over T steps.

    Returns:
        pred_all: (4, T) accumulated predictions
        gt_all:   (4, T) accumulated ground-truth
    """
    model.eval()
    preds = []
    gts = []

    for spec, gt_coeffs in dataloader:
        spec = spec.to(device)
        pred_coeffs = model(spec)  # (B, 4)
        preds.append(pred_coeffs.cpu())
        gts.append(gt_coeffs)

    pred_all = torch.cat(preds, dim=0).T  # (4, T)
    gt_all = torch.cat(gts, dim=0).T      # (4, T)
    return pred_all.numpy(), gt_all.numpy()


# ==========================================
# Visualization
# ==========================================

def plot_accumulated(pred, gt, out_path):
    """Plot accumulated (4, T) predictions vs ground-truth."""
    T = pred.shape[1]
    ch_names = ['W (omni)', 'Y (L-R)', 'Z (U-D)', 'X (F-B)']

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for i, ax in enumerate(axes.flat):
        ax.plot(gt[i], alpha=0.6, label='GT', linewidth=1)
        ax.plot(pred[i], alpha=0.6, label='Pred', linewidth=1)
        ax.set_title(f'SH Ch{i}: {ch_names[i]}')
        ax.set_xlabel('Step (t)')
        ax.set_ylabel('log1p(RMS)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'Accumulated Ambisonic SH Coefficients (T={T})', fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def plot_correlation(pred, gt, out_path):
    """Scatter plot: pred vs gt per SH channel."""
    ch_names = ['W (omni)', 'Y (L-R)', 'Z (U-D)', 'X (F-B)']

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    for i, ax in enumerate(axes):
        ax.scatter(gt[i], pred[i], s=8, alpha=0.4)
        lo = min(gt[i].min(), pred[i].min())
        hi = max(gt[i].max(), pred[i].max())
        ax.plot([lo, hi], [lo, hi], 'r--', linewidth=1, label='y=x')
        corr = np.corrcoef(gt[i], pred[i])[0, 1] if len(gt[i]) > 1 else 0
        ax.set_title(f'{ch_names[i]}  (r={corr:.3f})')
        ax.set_xlabel('GT')
        ax.set_ylabel('Pred')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle('Per-Channel Correlation', fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def plot_training_curve(train_losses, val_losses, out_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_losses, label='Train')
    if val_losses:
        ax.plot(val_losses, label='Val')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss (MSE)')
    ax.set_title('Training Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches='tight')
    plt.close(fig)


# ==========================================
# Main
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="Toy: estimate FOA SH params from echoes")
    parser.add_argument("--dataset_dir", type=str,
                        default="/root/storage/matterport3d_0303renew")
    parser.add_argument("--out_dir", type=str, default="./toy_ambi_out")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--stride", type=int, default=4,
                        help="Frame stride (skip rotated views)")
    parser.add_argument("--spec_size", type=int, nargs=2, default=[256, 512])
    parser.add_argument("--base_ch", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--test", action="store_true", help="Run test/accumulation only")
    parser.add_argument("--checkpoint", type=str, default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Device: {device}")

    # Datasets
    train_set = AmbiEstimationDataset(
        args.dataset_dir, split='train', stride=args.stride,
        spec_size=args.spec_size,
    )
    val_set = AmbiEstimationDataset(
        args.dataset_dir, split='val', stride=args.stride,
        spec_size=args.spec_size,
    )
    test_set = AmbiEstimationDataset(
        args.dataset_dir, split='test', stride=args.stride,
        spec_size=args.spec_size,
    )

    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_set, batch_size=args.batch_size,
                             shuffle=False, num_workers=args.num_workers)

    # Model
    model = AmbiSHEstimator(
        input_nc=2, base_ch=args.base_ch, sh_dim=4,
    ).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # Load checkpoint
    if args.checkpoint and os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['state_dict'])
        print(f"Loaded checkpoint: {args.checkpoint}")

    # ===== Test / accumulation mode =====
    if args.test:
        print("\n--- Accumulation Test ---")
        pred, gt = accumulate_predictions(model, test_loader, device)
        print(f"Accumulated shape: pred={pred.shape}, gt={gt.shape}")

        # Per-channel MSE
        per_ch_mse = np.mean((pred - gt) ** 2, axis=1)
        per_ch_corr = [np.corrcoef(gt[i], pred[i])[0, 1] for i in range(4)]
        ch_names = ['W', 'Y', 'Z', 'X']
        print("Per-channel results:")
        for i in range(4):
            print(f"  Ch{i} ({ch_names[i]}): MSE={per_ch_mse[i]:.6f}, r={per_ch_corr[i]:.4f}")
        print(f"  Overall MSE: {np.mean(per_ch_mse):.6f}")

        plot_accumulated(pred, gt, os.path.join(args.out_dir, 'accumulated.png'))
        plot_correlation(pred, gt, os.path.join(args.out_dir, 'correlation.png'))

        results = {
            'T': int(pred.shape[1]),
            'per_ch_mse': {ch_names[i]: float(per_ch_mse[i]) for i in range(4)},
            'per_ch_corr': {ch_names[i]: float(per_ch_corr[i]) for i in range(4)},
            'overall_mse': float(np.mean(per_ch_mse)),
        }
        with open(os.path.join(args.out_dir, 'test_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Saved to {args.out_dir}/")
        return

    # ===== Training =====
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float('inf')
    train_losses = []
    val_losses = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # Train
        model.train()
        epoch_loss = []
        for spec, gt_coeffs in train_loader:
            spec = spec.to(device)
            gt_coeffs = gt_coeffs.to(device)

            pred_coeffs = model(spec)  # (B, 4)
            loss = criterion(pred_coeffs, gt_coeffs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss.append(loss.item())

        scheduler.step()
        train_loss = np.mean(epoch_loss)
        train_losses.append(train_loss)

        # Validate
        model.eval()
        val_loss_items = []
        with torch.no_grad():
            for spec, gt_coeffs in val_loader:
                spec = spec.to(device)
                gt_coeffs = gt_coeffs.to(device)
                pred_coeffs = model(spec)
                loss = criterion(pred_coeffs, gt_coeffs)
                val_loss_items.append(loss.item())

        val_loss = np.mean(val_loss_items) if val_loss_items else float('nan')
        val_losses.append(val_loss)

        elapsed = time.time() - t0
        print(f"Epoch [{epoch}/{args.epochs}] "
              f"Train: {train_loss:.6f}  Val: {val_loss:.6f}  "
              f"LR: {scheduler.get_last_lr()[0]:.6f}  ({elapsed:.1f}s)")

        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'val_loss': val_loss,
            }, os.path.join(args.out_dir, 'best_model.pth'))
            print(f"  >> Saved best (val_loss={val_loss:.6f})")

        # Periodic checkpoint
        if epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'val_loss': val_loss,
            }, os.path.join(args.out_dir, f'ckpt_epoch{epoch}.pth'))

    # Training done — plot curve
    plot_training_curve(train_losses, val_losses,
                        os.path.join(args.out_dir, 'training_curve.png'))

    # Run accumulation on test set with best model
    print("\n--- Final Test (best model) ---")
    ckpt = torch.load(os.path.join(args.out_dir, 'best_model.pth'),
                       map_location=device, weights_only=False)
    model.load_state_dict(ckpt['state_dict'])

    pred, gt = accumulate_predictions(model, test_loader, device)
    print(f"Accumulated: pred={pred.shape}, gt={gt.shape}")

    per_ch_mse = np.mean((pred - gt) ** 2, axis=1)
    per_ch_corr = [np.corrcoef(gt[i], pred[i])[0, 1] if len(gt[i]) > 1 else 0
                   for i in range(4)]
    ch_names = ['W', 'Y', 'Z', 'X']
    print("Per-channel results:")
    for i in range(4):
        print(f"  Ch{i} ({ch_names[i]}): MSE={per_ch_mse[i]:.6f}, r={per_ch_corr[i]:.4f}")

    plot_accumulated(pred, gt, os.path.join(args.out_dir, 'accumulated.png'))
    plot_correlation(pred, gt, os.path.join(args.out_dir, 'correlation.png'))

    results = {
        'best_epoch': int(ckpt['epoch']),
        'best_val_loss': float(ckpt['val_loss']),
        'T': int(pred.shape[1]),
        'per_ch_mse': {ch_names[i]: float(per_ch_mse[i]) for i in range(4)},
        'per_ch_corr': {ch_names[i]: float(per_ch_corr[i]) for i in range(4)},
        'overall_mse': float(np.mean(per_ch_mse)),
        'train_losses': [float(x) for x in train_losses],
        'val_losses': [float(x) for x in val_losses],
    }
    with open(os.path.join(args.out_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nDone. All outputs in: {os.path.abspath(args.out_dir)}")


if __name__ == '__main__':
    main()
