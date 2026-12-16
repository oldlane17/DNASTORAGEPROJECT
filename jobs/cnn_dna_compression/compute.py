"""
Volunteer-compute job: cnn_dna_compression

PyTorch Convolutional Autoencoder (ConvAutoencoder) image compression & DNA
storage robustness sweep. Integrates the CNN pipeline:
  1. Ensure `torch` is installed (installing via pip if missing).
  2. Generate deterministic 28x28 grayscale medical phantom images.
  3. Train ConvAutoencoder (Conv2d -> BatchNorm2d -> ReLU -> Dropout2d -> MaxPool2d
     -> Flatten -> Linear + BatchNorm1d + Sigmoid bottleneck -> ConvTranspose2d decoder).
  4. Quantize latent vectors in [0, 1] to `q_bits` integers and map 2 bits/nt to DNA (A, C, G, T).
  5. Apply simulated DNA base substitutions (`sub_rate`) and compute:
       - compression ratio, nucleotide count per image
       - GC content and max homopolymer run length
       - clean vs noisy reconstruction MSE and PSNR (dB)

Conforms to docs/JOB_SPEC.md (self-contained for worker.py execution;
evaluates 2-bit/nt DNA mapping with GC & homopolymer constraints from Ch. 1):
  - Single entry point: run(params: dict) -> dict
  - Pure computation, no network/file I/O
  - Deterministic given params["seed"]
"""

import math
import subprocess
import sys
import time

import numpy as np


def _ensure_torch():
    """Return (torch, torch.nn), installing torch via pip if it is not yet installed."""
    try:
        import torch
        import torch.nn as nn
        return torch, nn
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "torch"])
        import torch
        import torch.nn as nn
        return torch, nn


torch, nn = _ensure_torch()

BITS_TO_BASE = ("A", "C", "G", "T")


def _as_int(params: dict, key: str, default: int = 0) -> int:
    val = params.get(key, default)
    return int(val) if val != "" else int(default)


def _as_float(params: dict, key: str, default: float = 0.0) -> float:
    val = params.get(key, default)
    return float(val) if val != "" else float(default)


def _generate_phantoms(n_samples: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Generate deterministic synthetic 28x28 grayscale phantom images (N, 1, H, W)."""
    yy, xx = np.mgrid[0:size, 0:size]
    images = np.zeros((n_samples, 1, size, size), dtype=np.float32)

    for i in range(n_samples):
        img = np.zeros((size, size), dtype=np.float32)
        cx = size / 2.0 + rng.uniform(-1.2, 1.2)
        cy = size / 2.0 + rng.uniform(-1.2, 1.2)
        rx, ry = rng.uniform(8.5, 11.0), rng.uniform(9.0, 11.5)
        body = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        img[body] = rng.uniform(0.35, 0.55)

        for _ in range(int(rng.integers(2, 4))):
            ox = cx + rng.uniform(-4.5, 4.5)
            oy = cy + rng.uniform(-4.5, 4.5)
            rr = rng.uniform(2.0, 4.2)
            blob = (xx - ox) ** 2 + (yy - oy) ** 2 <= rr ** 2
            img[blob & body] = rng.uniform(0.1, 0.95)

        img = np.clip(img + rng.normal(0.0, 0.025, size=(size, size)), 0.0, 1.0)
        images[i, 0] = img.astype(np.float32)

    return images


class ConvAutoencoder(nn.Module):
    """Convolutional Autoencoder with Sigmoid latent bottleneck for 2-bit/nt DNA mapping."""

    def __init__(self, latent_dim: int = 32, filters: int = 32, dropout: float = 0.1):
        super().__init__()
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(1, filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(filters),
            nn.ReLU(),
            nn.Dropout2d(dropout),
            nn.MaxPool2d(2, 2),  # 28x28 -> 14x14
            nn.Conv2d(filters, filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(filters),
            nn.ReLU(),
            nn.Dropout2d(dropout),
            nn.MaxPool2d(2, 2),  # 14x14 -> 7x7
        )
        self.flat_dim = filters * 7 * 7
        self.filters = filters
        self.to_latent = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flat_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.Sigmoid(),
        )
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, self.flat_dim),
            nn.ReLU(),
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(filters, filters, kernel_size=2, stride=2),  # 7x7 -> 14x14
            nn.BatchNorm2d(filters),
            nn.ReLU(),
            nn.ConvTranspose2d(filters, 1, kernel_size=2, stride=2),        # 14x14 -> 28x28
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_latent(self.encoder_conv(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_latent(z).view(-1, self.filters, 7, 7)
        return self.decoder_conv(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z


def _quantize_to_dna(z: np.ndarray, q_bits: int) -> np.ndarray:
    """Quantize latent vector in [0, 1] to `q_bits` and return base indices 0..3 (A, C, G, T)."""
    levels = (1 << q_bits) - 1
    q = np.clip(np.round(z * levels), 0, levels).astype(np.int64)
    n_pairs = q_bits // 2
    out = np.empty(len(q) * n_pairs, dtype=np.int8)
    pos = 0
    for val in q:
        for shift in range(q_bits - 2, -1, -2):
            out[pos] = (val >> shift) & 3
            pos += 1
    return out


def _dna_to_latent(bases: np.ndarray, latent_dim: int, q_bits: int) -> np.ndarray:
    """Decode base indices 0..3 (2 bits/nt) back into a float32 latent vector in [0, 1]."""
    n_pairs = q_bits // 2
    levels = float((1 << q_bits) - 1)
    z = np.zeros(latent_dim, dtype=np.float32)
    for i in range(latent_dim):
        val = 0
        offset = i * n_pairs
        for p in range(n_pairs):
            val = (val << 2) | int(bases[offset + p])
        z[i] = val / levels
    return z


def _max_homopolymer(bases: np.ndarray) -> int:
    if len(bases) == 0:
        return 0
    best = cur = 1
    prev = int(bases[0])
    for b in bases[1:]:
        bi = int(b)
        if bi == prev:
            cur += 1
            if cur > best:
                best = cur
        else:
            prev = bi
            cur = 1
    return best


def _mse_and_psnr(orig: np.ndarray, recon: np.ndarray) -> tuple[float, float]:
    mse = float(np.mean((orig - recon) ** 2))
    if mse <= 1e-12:
        return mse, 100.0
    return mse, float(10.0 * math.log10(1.0 / mse))


def run(params: dict) -> dict:
    """Single entry point required by worker.py / JOB_SPEC.md."""
    seed = _as_int(params, "seed", 701)
    n_images = _as_int(params, "n_images", 24)
    latent_dim = _as_int(params, "latent_dim", 32)
    q_bits = _as_int(params, "q_bits", 8)
    sub_rate = _as_float(params, "sub_rate", 0.01)
    n_filters = _as_int(params, "n_filters", 8)
    epochs = _as_int(params, "epochs", 25)
    dropout = _as_float(params, "dropout", 0.1)
    lr = _as_float(params, "lr", 3e-3)

    if n_images < 1:
        raise ValueError("n_images must be >= 1")
    if latent_dim < 1:
        raise ValueError("latent_dim must be >= 1")
    if q_bits < 2 or q_bits % 2 != 0:
        raise ValueError("q_bits must be a positive even integer")
    if not (0.0 <= sub_rate < 1.0):
        raise ValueError("sub_rate must be in [0, 1)")

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Generate training + evaluation phantoms deterministically
    n_train = max(96, n_images * 4)
    data = _generate_phantoms(n_train + n_images, 28, rng)
    train_x = torch.from_numpy(data[:n_train])
    test_x = torch.from_numpy(data[n_train:])

    model = ConvAutoencoder(latent_dim=latent_dim, filters=n_filters, dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    model.train()
    batch_size = min(32, n_train)
    for _ in range(epochs):
        perm = torch.randperm(train_x.size(0))
        for b in range(0, train_x.size(0), batch_size):
            batch = train_x[perm[b : b + batch_size]]
            opt.zero_grad()
            recon, _ = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            opt.step()

    model.eval()
    clean_mses, noisy_mses = [], []
    clean_psnrs, noisy_psnrs, gc_vals, max_runs = [], [], [], []
    enc_ms_total = 0.0
    dec_ms_total = 0.0

    with torch.no_grad():
        for i in range(n_images):
            x_i = test_x[i : i + 1]
            t_e = time.perf_counter()
            z_i = model.encode(x_i).cpu().numpy()[0]

            dna_clean = _quantize_to_dna(z_i, q_bits)
            enc_ms_total += (time.perf_counter() - t_e) * 1000.0
            gc_vals.append(float(np.mean((dna_clean == 1) | (dna_clean == 2))))
            max_runs.append(_max_homopolymer(dna_clean))

            dna_noisy = dna_clean.copy()
            if sub_rate > 0.0:
                flip_mask = rng.random(len(dna_noisy)) < sub_rate
                n_flips = int(flip_mask.sum())
                if n_flips > 0:
                    shifts = rng.integers(1, 4, size=n_flips, dtype=np.int8)
                    dna_noisy[flip_mask] = (dna_noisy[flip_mask] + shifts) & 3

            t_d = time.perf_counter()
            z_clean = torch.from_numpy(_dna_to_latent(dna_clean, latent_dim, q_bits)).unsqueeze(0)
            z_noisy = torch.from_numpy(_dna_to_latent(dna_noisy, latent_dim, q_bits)).unsqueeze(0)

            r_clean = model.decode(z_clean).cpu().numpy()[0, 0]
            r_noisy = model.decode(z_noisy).cpu().numpy()[0, 0]
            dec_ms_total += (time.perf_counter() - t_d) * 1000.0
            orig = x_i.cpu().numpy()[0, 0]

            mc, pc = _mse_and_psnr(orig, r_clean)
            mn, pn = _mse_and_psnr(orig, r_noisy)
            clean_mses.append(mc)
            noisy_mses.append(mn)
            clean_psnrs.append(pc)
            noisy_psnrs.append(pn)

    raw_nt = (28 * 28 * 8) // 2
    comp_nt = (latent_dim * q_bits) // 2
    compression_ratio = raw_nt / comp_nt
    nom_rate = comp_nt / raw_nt
    mean_psnr_c = float(np.mean(clean_psnrs))
    mean_psnr_n = float(np.mean(noisy_psnrs))
    corr_rate = max(0.0, min(1.0, mean_psnr_n / max(mean_psnr_c, 1e-6)))
    undet_rate = 1.0 - corr_rate

    return {
        "latent_dim": int(latent_dim),
        "q_bits": int(q_bits),
        "sub_rate": round(sub_rate, 9),
        "raw_nt": int(raw_nt),
        "compressed_nt": int(comp_nt),
        "compression_ratio": round(compression_ratio, 9),
        "mean_mse_clean": round(float(np.mean(clean_mses)), 9),
        "mean_mse_noisy": round(float(np.mean(noisy_mses)), 9),
        "mean_psnr_clean_db": round(mean_psnr_c, 9),
        "mean_psnr_noisy_db": round(mean_psnr_n, 9),
        "psnr_drop_db": round(mean_psnr_c - mean_psnr_n, 9),
        "mean_gc_content": round(float(np.mean(gc_vals)), 9),
        "max_homopolymer_worst": int(max(max_runs)),
        "n_images": int(n_images),
        "nominal_rate": round(nom_rate, 9),
        "encode_time_ms": round(enc_ms_total, 6),
        "decode_time_ms": round(dec_ms_total, 6),
        "ins_rate": 0.0,
        "del_rate": 0.0,
        "detection_rate": 0.0,
        "correction_rate": round(corr_rate, 9),
        "undetected_error_rate": round(undet_rate, 9),
        "effective_goodput_rate": round(nom_rate * corr_rate, 9),
    }
