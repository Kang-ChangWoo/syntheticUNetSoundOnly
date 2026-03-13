import os
import torch
import torchaudio
import numpy as np
import torch.nn.functional as F
import torchaudio.transforms as T
from torch.utils.data import Dataset
from scipy.special import lpmv
from scipy.special import factorial as sp_factorial


# ==========================================
# SH Functions (ACN / SN3D convention)
# ==========================================
def _acn_to_nm(acn):
    n = int(np.floor(np.sqrt(acn)))
    m = acn - n * n - n
    return n, m


def _sn3d_norm(n, m):
    m_abs = abs(m)
    delta = 1.0 if m == 0 else 0.0
    return np.sqrt((2.0 - delta) * sp_factorial(n - m_abs, exact=True)
                   / sp_factorial(n + m_abs, exact=True))


def _real_sh_sn3d(acn, elevation, azimuth):
    n, m = _acn_to_nm(acn)
    m_abs = abs(m)
    N = _sn3d_norm(n, m)
    P = (-1)**m_abs * lpmv(m_abs, n, np.sin(elevation))
    if m > 0:
        return N * P * np.cos(m * azimuth)
    elif m == 0:
        return N * P
    else:
        return N * P * np.sin(m_abs * azimuth)


def sh_basis_matrix(max_order, elevation, azimuth):
    """Compute SH basis matrix for given grid. Returns (N_pixels, N_channels)."""
    n_ch = (max_order + 1) ** 2
    el_flat = elevation.ravel()
    az_flat = azimuth.ravel()
    B = np.zeros((el_flat.size, n_ch))
    for q in range(n_ch):
        B[:, q] = _real_sh_sn3d(q, el_flat, az_flat)
    return B


def reconstruct_energy_map(sh_coeffs, B):
    """Reconstruct RMS energy map from SH coefficients.

    Args:
        sh_coeffs: (n_ch, T) SH time-domain signals
        B: (N_pixels, n_ch) precomputed SH basis matrix
    Returns:
        (N_pixels,) RMS energy at each spatial direction
    """
    n_ch = B.shape[1]
    A = sh_coeffs[:n_ch]
    C = A @ A.T / A.shape[1]  # (n_ch, n_ch) covariance
    BC = B @ C
    power = np.sum(BC * B, axis=1)
    return np.sqrt(np.maximum(power, 0))


def reconstruct_per_component_maps(sh_coeffs, B):
    """Reconstruct per-SH-component energy maps.

    For FOA (order 1), produces 4 maps — one per SH basis:
      Ch0: Y_0^0  (omnidirectional)
      Ch1: Y_1^{-1} (left-right / Y-axis)
      Ch2: Y_1^0  (up-down / Z-axis)
      Ch3: Y_1^1  (front-back / X-axis)

    Each map = |B_q * rms(a_q)|, where a_q is the time-domain signal
    for the q-th SH channel, and B_q is the q-th SH basis pattern.

    Args:
        sh_coeffs: (n_ch, T) SH time-domain signals
        B: (N_pixels, n_ch) precomputed SH basis matrix
    Returns:
        (n_ch, N_pixels) per-component spatial energy maps
    """
    n_ch = B.shape[1]
    A = sh_coeffs[:n_ch]
    # RMS energy per SH channel
    rms = np.sqrt(np.mean(A ** 2, axis=1))  # (n_ch,)
    # Weight each basis pattern by its RMS energy
    maps = B * rms[None, :]  # (N_pixels, n_ch) broadcast
    return maps.T  # (n_ch, N_pixels)


def get_scene_split(dataset_dir, split_ratio, seed=42):
    """Split scenes into train/val/test at the scene level (8:1:1).

    Returns:
        dict with keys 'train', 'val', 'test', each a sorted list of scene names.
    """
    scenes = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])

    rng = np.random.RandomState(seed)
    rng.shuffle(scenes)

    n = len(scenes)
    n_train = int(n * split_ratio[0])
    n_val = int(n * split_ratio[1])

    split = {
        'train': sorted(scenes[:n_train]),
        'val': sorted(scenes[n_train:n_train + n_val]),
        'test': sorted(scenes[n_train + n_val:]),
    }

    print(f"Scene split — train: {len(split['train'])}, "
          f"val: {len(split['val'])}, test: {len(split['test'])}")
    return split


class SoundSpacesDataset(Dataset):
    """Sound-Spaces dataset: binaural echoes -> ERP depth."""

    def __init__(self, cfg, split='train'):
        self.cfg = cfg
        self.root_dir = cfg.dataset.dataset_dir
        self.audio_format = cfg.dataset.audio_format
        self.depth_type = cfg.dataset.depth_type
        self.max_depth = cfg.dataset.max_depth
        self.min_depth = cfg.dataset.min_depth
        self.use_ambisonic = getattr(cfg.dataset, 'use_ambisonic', False)
        self.use_depth_sh = getattr(cfg.dataset, 'use_depth_sh', False)
        self.depth_sh_order = int(getattr(cfg.dataset, 'depth_sh_order', 1))

        # Get scene-level split
        scene_split = get_scene_split(
            self.root_dir,
            cfg.dataset.split_ratio,
            seed=cfg.dataset.split_seed,
        )
        self.scenes = scene_split[split]

        # Build sample list: (scene_id, sample_idx)
        self.samples = []
        skipped = 0
        for scene in self.scenes:
            audio_dir = os.path.join(self.root_dir, scene, 'audio_wav')
            depth_dir = os.path.join(self.root_dir, scene, f'{self.depth_type}_depth')

            if not os.path.isdir(audio_dir) or not os.path.isdir(depth_dir):
                continue

            # If ambisonic is required, check that ambi1_npy dir exists
            if self.use_ambisonic:
                ambi_dir = os.path.join(self.root_dir, scene, 'ambi1_npy')
                if not os.path.isdir(ambi_dir):
                    continue

            # Count available samples by checking audio .wav files
            audio_files = sorted([
                f for f in os.listdir(audio_dir)
                if f.endswith('.wav')
            ])

            for af in audio_files:
                idx = af.replace('audio_', '').replace('.wav', '')
                depth_file = f'{self.depth_type}_depth_{idx}.npy'
                depth_path = os.path.join(depth_dir, depth_file)
                if not os.path.exists(depth_path):
                    continue

                # If ambisonic required, check that the ambi npy file exists
                if self.use_ambisonic:
                    ambi_path = os.path.join(self.root_dir, scene, 'ambi1_npy', f'ambi1_{idx}.npy')
                    if not os.path.exists(ambi_path):
                        continue

                # Filter out samples with >10% no-depth pixels
                depth = np.load(depth_path).astype(np.float32)
                no_depth_ratio = np.mean(depth <= 0)
                if no_depth_ratio > 0.1:
                    skipped += 1
                    continue

                self.samples.append((scene, idx))

        print(f"[{split}] {len(self.samples)} samples from {len(self.scenes)} scenes "
              f"(filtered {skipped} with >10% no-depth)"
              f"{' [ambisonic=ON]' if self.use_ambisonic else ''}")

        # Precompute SH basis matrix for ERP grid (reused for all samples)
        if self.use_ambisonic or self.use_depth_sh:
            h, w = cfg.dataset.images_size
            h, w = int(h), int(w)
            jj, ii = np.meshgrid(np.arange(w), np.arange(h))
            az_grid = (jj + 0.5) / w * 2 * np.pi - np.pi
            el_grid = np.pi / 2 - (ii + 0.5) / h * np.pi

            if self.use_depth_sh:
                sh_order = self.depth_sh_order
            else:
                sh_order = 1  # FOA ambisonic = order 1
            self._sh_basis = sh_basis_matrix(sh_order, el_grid, az_grid)  # (H*W, n_ch)
            self._erp_shape = (h, w)
            self._sh_n_ch = (sh_order + 1) ** 2
            self._el_flat = el_grid.reshape(-1)  # for cos-weighted SH fit
            print(f"  Precomputed SH basis matrix: {self._sh_basis.shape} (order={sh_order})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        scene, sample_idx = self.samples[idx]

        # --- Load binaural echoes ---
        audio_path = os.path.join(
            self.root_dir, scene, 'audio_wav', f'audio_{sample_idx}.wav'
        )
        waveform, sr = torchaudio.load(audio_path)  # (2, N)
        waveform = waveform.clone()  # torchaudio returns non-resizable storage

        # STFT parameters - SoundSpaces standard settings
        n_fft = 512
        hop_length = 160
        win_length = 400

        # Cut audio within 20m round-trip distance
        # Sound travels at ~340 m/s, so 20 * 2 / 340 gives max round-trip time
        audio_max_depth = 20.0
        cut = int((2*audio_max_depth / 340) * sr) #2 * 
        waveform = waveform[:, :cut] 

        if 'spectrogram' in self.audio_format:
            audio = self._get_spectrogram(waveform, n_fft=n_fft, power=1.0, win_length=win_length, hop_length=hop_length)
            
            # Resize spectrogram to fixed size using F.interpolate
            images_size = self.cfg.dataset.images_size
            if hasattr(images_size, '__iter__') and not isinstance(images_size, (str, bytes)):
                target_size = tuple(int(x) for x in images_size)
            else:
                target_size = (int(images_size), int(images_size))
            audio = F.interpolate(
                audio.unsqueeze(0), size=target_size, mode='nearest'
            ).squeeze(0)
        elif 'waveform' in self.audio_format:
            audio = waveform
        else:
            raise ValueError(f"Unknown audio_format: {self.audio_format}")

        # --- Load ERP depth ---
        depth_path = os.path.join(
            self.root_dir, scene, f'{self.depth_type}_depth',
            f'{self.depth_type}_depth_{sample_idx}.npy'
        )
        depth = np.load(depth_path).astype(np.float32)  # (H, W)

        # Clean up invalid values
        depth = np.nan_to_num(depth)
        depth[depth == -np.inf] = 0
        depth[depth == np.inf] = 0
        depth[depth < 0.0] = 0.0
        depth[depth > self.max_depth] = self.max_depth

        gt_depth = torch.from_numpy(depth).unsqueeze(0)  # (1, H, W)

        if 'resize' in self.cfg.dataset.preprocess:
            h, w = self.cfg.dataset.images_size
            gt_depth = F.interpolate(gt_depth.unsqueeze(0), size=(h, w), mode='nearest').squeeze(0)
        if self.cfg.dataset.depth_norm:
            gt_depth = gt_depth / self.max_depth

        if self.use_depth_sh:
            # Weighted least-squares SH fit (cos-elevation weighting + depth masking)
            # Reference: EDA/_2_plot-audioSH-ERP/sh_vis.py :: fit_sh_fast
            h, w = self._erp_shape
            n_ch = self._sh_n_ch
            depth_2d = gt_depth.squeeze(0).numpy().astype(np.float64)  # (H, W)
            f_flat = depth_2d.ravel()  # (H*W,)

            # Valid mask: finite & positive depth
            valid = np.isfinite(f_flat) & (f_flat > 0)

            # Percentile clipping on valid pixels
            if valid.any():
                lo, hi = np.percentile(f_flat[valid], (5, 95))
                f_flat = np.clip(f_flat, lo, hi)

            f_v = f_flat[valid]
            el_v = self._el_flat[valid]
            B_v = self._sh_basis[valid]

            # cos(elevation) weighting — corrects ERP area distortion
            eps = 1e-8
            w_cos = np.clip(np.cos(el_v), 0.0, None) + eps
            BW = B_v * w_cos[:, None]
            lhs = B_v.T @ BW        # (n_ch, n_ch)
            rhs = B_v.T @ (w_cos * f_v)  # (n_ch,)
            coeffs = np.linalg.solve(lhs, rhs)  # (n_ch,)

            # Reconstruct per-component maps: each channel = c_q * Y_q
            depth_sh_maps = (self._sh_basis * coeffs[None, :]).T.reshape(n_ch, h, w).astype(np.float32)

            # Per-channel normalization to [-1, 1]
            for ch in range(n_ch):
                cmax = np.abs(depth_sh_maps[ch]).max()
                if cmax > 0:
                    depth_sh_maps[ch] = depth_sh_maps[ch] / cmax

            depth_sh = torch.from_numpy(depth_sh_maps)  # (n_ch, H, W)
            return audio.contiguous(), gt_depth.contiguous(), depth_sh.contiguous()

        if self.use_ambisonic:
            # Load FOA ambisonic from npy (4 channels in ACN order: W, Y, Z, X)
            ambi_path = os.path.join(
                self.root_dir, scene, 'ambi1_npy', f'ambi1_{sample_idx}.npy'
            )
            sh_coeffs = np.load(ambi_path).astype(np.float64)  # (4, N)

            # Reconstruct per-component spatial maps using SH basis
            # Each map = SH basis pattern * RMS energy of that component
            h, w = self._erp_shape
            component_maps = reconstruct_per_component_maps(
                sh_coeffs, self._sh_basis
            )  # (4, H*W)
            component_maps = component_maps.reshape(4, h, w).astype(np.float32)

            # Per-channel normalization to [-1, 1]
            for ch in range(4):
                cmax = np.abs(component_maps[ch]).max()
                if cmax > 0:
                    component_maps[ch] = component_maps[ch] / cmax

            ambi_erp = torch.from_numpy(component_maps)  # (4, H, W)
            return audio.contiguous(), gt_depth.contiguous(), ambi_erp.contiguous()

        return audio.contiguous(), gt_depth.contiguous()

    def _get_spectrogram(self, waveform, n_fft=512, power=1.0,
                         win_length=64, hop_length=16):
        spectrogram = T.Spectrogram(
            n_fft=n_fft,
            win_length=win_length,
            power=power,
            hop_length=hop_length,
        )
        return spectrogram(waveform)
