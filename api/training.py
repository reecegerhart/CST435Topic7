"""Variational autoencoder (VAE) over the synthetic image dataset.

Model code only -- pulled in by the FastAPI service, never by Streamlit. A compact MLP
VAE compresses each 28x28 image to a **2-D latent** and reconstructs it, and supports
generate / reconstruct / interpolate / latent-scatter. Trained **unsupervised**.

Weights are serialised with ``torch.save`` and loaded with ``weights_only=True``
(tensors + ints only), so a tampered database row cannot execute code on load.
The DDPM counterpart lives in ``api/ddpm.py``.
"""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch import nn

LATENT_DIM = 2
HIDDEN = 256


class VAE(nn.Module):
    """MLP VAE: encoder -> (mu, logvar) -> reparameterise -> decoder."""

    def __init__(self, img_size: int, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.d = img_size * img_size
        self.enc = nn.Sequential(nn.Linear(self.d, HIDDEN), nn.ReLU())
        self.fc_mu = nn.Linear(HIDDEN, latent_dim)
        self.fc_logvar = nn.Linear(HIDDEN, latent_dim)
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, self.d), nn.Sigmoid()
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)
        return self.decode(z), mu, logvar


@dataclass
class LoadedVAE:
    model: VAE
    img_size: int
    latent_dim: int


def _to_matrix(images_uint8: np.ndarray) -> torch.Tensor:
    x = images_uint8.astype(np.float32) / 255.0
    return torch.from_numpy(x).reshape(images_uint8.shape[0], -1)


def _split(n: int, test_size: float, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = int(n * test_size)
    return idx[n_test:], idx[:n_test]


def _vae_loss(recon, x, mu, logvar):
    """Return (per-image reconstruction BCE, per-image KL)."""
    bce = nn.functional.binary_cross_entropy(recon, x, reduction="none").sum(1).mean()
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)).mean()
    return bce, kl


def serialize(model: VAE, img_size: int) -> bytes:
    buf = io.BytesIO()
    torch.save({"state_dict": model.state_dict(), "img_size": img_size, "latent_dim": LATENT_DIM}, buf)
    return buf.getvalue()


def load(weights: bytes) -> LoadedVAE:
    obj = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
    model = VAE(obj["img_size"], obj["latent_dim"])
    model.load_state_dict(obj["state_dict"])
    model.eval()
    return LoadedVAE(model, obj["img_size"], obj["latent_dim"])


def train_vae(
    n_rows: int,
    img_size: int,
    noise: float,
    seed: int,
    lr: float,
    batch_size: int,
    epochs: int,
    test_size: float = 0.2,
    train_seed: int = 0,
) -> Tuple[Dict[str, float], bytes, List[float]]:
    """Regenerate the dataset from its seed, train the VAE, return metrics + weights bytes.

    Seeded (``train_seed`` drives init + shuffling + reparameterisation noise).
    """
    from shared.data import generate_images

    images, _ = generate_images(n_rows, img_size=img_size, noise=noise, seed=seed)
    train_idx, test_idx = _split(len(images), test_size)
    x_train, x_test = _to_matrix(images[train_idx]), _to_matrix(images[test_idx])

    torch.manual_seed(train_seed)
    model = VAE(img_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n = x_train.shape[0]
    history: List[float] = []
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for s in range(0, n, batch_size):
            xb = x_train[perm[s : s + batch_size]]
            optimizer.zero_grad()
            recon, mu, logvar = model(xb)
            bce, kl = _vae_loss(recon, xb, mu, logvar)
            (bce + kl).backward()
            optimizer.step()
            total += (bce + kl).item() * xb.shape[0]
        history.append(total / n)

    model.eval()
    with torch.no_grad():  # deterministic held-out metrics: decode the posterior MEAN
        mu, logvar = model.encode(x_test)
        bce, kl = _vae_loss(model.decode(mu), x_test, mu, logvar)
    r, k = float(bce.item()), float(kl.item())
    return {"recon_loss": r, "kl": k, "elbo": -(r + k)}, serialize(model, img_size), history


def _png_b64(vec01: torch.Tensor, img_size: int) -> str:
    arr = (vec01.clamp(0, 1).reshape(img_size, img_size).numpy() * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def z_for_seed(m: LoadedVAE, seed: int) -> List[float]:
    g = torch.Generator().manual_seed(seed)
    return [float(v) for v in torch.randn(m.latent_dim, generator=g).tolist()]


def decode_gray(m: LoadedVAE, z: List[float]) -> np.ndarray:
    """Decode one latent point to a [H, W] uint8 image."""
    z_t = torch.tensor(z[: m.latent_dim], dtype=torch.float32)
    with torch.no_grad():
        img = m.model.decode(z_t.unsqueeze(0))[0]
    return (img.clamp(0, 1).reshape(m.img_size, m.img_size).numpy() * 255).astype(np.uint8)


def reconstruct(m: LoadedVAE, gray_uint8: np.ndarray) -> Dict[str, object]:
    x = _to_matrix(gray_uint8[None, :, :])
    with torch.no_grad():
        mu, _ = m.model.encode(x)
        recon = m.model.decode(mu)
        recon_mse = float(((recon - x) ** 2).mean().item())
    return {
        "input_png": _png_b64(x[0], m.img_size),
        "recon_png": _png_b64(recon[0], m.img_size),
        "z": [float(v) for v in mu[0].tolist()],
        "recon_mse": recon_mse,
    }


def interpolate(m: LoadedVAE, gray_a: np.ndarray, gray_b: np.ndarray, steps: int) -> Dict[str, object]:
    xa, xb = _to_matrix(gray_a[None]), _to_matrix(gray_b[None])
    with torch.no_grad():
        za, _ = m.model.encode(xa)
        zb, _ = m.model.encode(xb)
        frames = [
            _png_b64(m.model.decode((1.0 - t) * za + t * zb)[0], m.img_size)
            for t in np.linspace(0.0, 1.0, steps)
        ]
    return {"frames": frames, "z_a": [float(v) for v in za[0].tolist()], "z_b": [float(v) for v in zb[0].tolist()]}


def latent_coords(m: LoadedVAE, images_uint8: np.ndarray) -> List[List[float]]:
    with torch.no_grad():
        mu, _ = m.model.encode(_to_matrix(images_uint8))
    return [[float(v) for v in row] for row in mu.tolist()]
