"""
SoundSpaces KD Dataset: returns (spectrogram, ERP_RGB, GT_depth) tuples.
"""
import os
import torch
import torchaudio
import numpy as np
import torch.nn.functional as F
import torchaudio.transforms as T
from torch.utils.data import Dataset
from PIL import Image

from dataloader.SoundSpaces_Dataset import get_scene_split


class SoundSpacesKDDataset(Dataset):
    """Returns (spectrogram, erp_rgb, gt_depth) for KD training."""

    def __init__(self, cfg, split='train'):
        self.cfg = cfg
        self.root_dir = cfg.dataset.dataset_dir
        self.audio_format = cfg.dataset.audio_format
        self.depth_type = cfg.dataset.depth_type
        self.max_depth = cfg.dataset.max_depth
        self.min_depth = cfg.dataset.min_depth

        scene_split = get_scene_split(
            self.root_dir, cfg.dataset.split_ratio, seed=cfg.dataset.split_seed,
        )
        self.scenes = scene_split[split]

        h, w = int(cfg.dataset.images_size[0]), int(cfg.dataset.images_size[1])
        self._target_size = (h, w)

        # Build sample list: require audio + depth + erp_rgb
        self.samples = []
        skipped = 0
        for scene in self.scenes:
            audio_dir = os.path.join(self.root_dir, scene, 'audio_wav')
            depth_dir = os.path.join(self.root_dir, scene, f'{self.depth_type}_depth')
            rgb_dir = os.path.join(self.root_dir, scene, f'{self.depth_type}_rgb')

            if not all(os.path.isdir(d) for d in [audio_dir, depth_dir, rgb_dir]):
                continue

            audio_files = sorted(f for f in os.listdir(audio_dir) if f.endswith('.wav'))
            for af in audio_files:
                idx = af.replace('audio_', '').replace('.wav', '')
                depth_path = os.path.join(depth_dir, f'{self.depth_type}_depth_{idx}.npy')
                rgb_path = os.path.join(rgb_dir, f'{self.depth_type}_{idx}.png')

                if not os.path.exists(depth_path) or not os.path.exists(rgb_path):
                    continue

                depth = np.load(depth_path).astype(np.float32)
                if np.mean(depth <= 0) > 0.1:
                    skipped += 1
                    continue

                self.samples.append((scene, idx))

        print(f"[{split}] {len(self.samples)} KD samples from {len(self.scenes)} scenes "
              f"(filtered {skipped} with >10% no-depth)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        scene, sample_idx = self.samples[idx]
        h, w = self._target_size

        # --- Spectrogram ---
        audio_path = os.path.join(self.root_dir, scene, 'audio_wav', f'audio_{sample_idx}.wav')
        waveform, sr = torchaudio.load(audio_path)
        waveform = waveform.clone()

        cut = int((2 * 20.0 / 340) * sr)
        waveform = waveform[:, :cut]

        n_fft, hop_length, win_length = 512, 160, 400
        spec_transform = T.Spectrogram(n_fft=n_fft, win_length=win_length,
                                        power=1.0, hop_length=hop_length)
        audio = spec_transform(waveform)  # [2, F, T]
        audio = F.interpolate(audio.unsqueeze(0), size=(h, w), mode='nearest').squeeze(0)

        # --- ERP RGB ---
        rgb_path = os.path.join(
            self.root_dir, scene, f'{self.depth_type}_rgb',
            f'{self.depth_type}_{sample_idx}.png',
        )
        rgb = Image.open(rgb_path).convert('RGB').resize((w, h), Image.BILINEAR)
        rgb = torch.from_numpy(np.array(rgb, dtype=np.float32) / 255.0)
        rgb = rgb.permute(2, 0, 1)  # [3, H, W]

        # --- GT Depth ---
        depth_path = os.path.join(
            self.root_dir, scene, f'{self.depth_type}_depth',
            f'{self.depth_type}_depth_{sample_idx}.npy',
        )
        depth = np.load(depth_path).astype(np.float32)
        depth = np.nan_to_num(depth)
        depth[depth == -np.inf] = 0
        depth[depth == np.inf] = 0
        depth[depth < 0.0] = 0.0
        depth[depth > self.max_depth] = self.max_depth
        gt_depth = torch.from_numpy(depth).unsqueeze(0)  # [1, H, W]
        gt_depth = F.interpolate(gt_depth.unsqueeze(0), size=(h, w), mode='nearest').squeeze(0)

        if self.cfg.dataset.depth_norm:
            gt_depth = gt_depth / self.max_depth

        return audio.contiguous(), rgb.contiguous(), gt_depth.contiguous()
