"""Denoising diffusion probabilistic model (DDPM) over the synthetic shape images.

Model code only -- imported by the FastAPI tier, never by Streamlit.

Implements the Ho et al. (2020) recipe at a size a free CPU tier can train:

  * **forward process**  q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I)  (closed form),
  * **training loss**    the simple noise-prediction MSE  E || eps - eps_theta(x_t, t) ||^2,
  * **reverse process**  ancestral sampling  x_{t-1} = mu_theta(x_t, t) + sigma_t z,  sigma_t^2 = beta_t.

See ``docs/DERIVATIONS.md`` for how the ELBO reduces to that MSE.

Reproducibility: training draws every random number from a seeded torch generator
(init, shuffling, timesteps, noise), and sampling draws **per-sample** noise from
``torch.Generator().manual_seed(seed + k)``, so sample ``k`` of a request is
bit-identical whatever the batch size -- ``/sample_ddpm`` under a fixed seed is
deterministic (tested), which is what makes a provenance manifest *re-verifiable*.
"""
from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn

DEFAULT_TIMESTEPS = 100
BASE_CH = 32


# ---------------------------------------------------------------------------
# Noise schedule  (closed-form forward process)
# ---------------------------------------------------------------------------
class Schedule:
    """Linear beta schedule, rescaled so a short chain (T=100) still reaches ~pure noise."""

    def __init__(self, timesteps: int):
        self.T = int(timesteps)
        scale = 1000.0 / self.T
        betas = torch.linspace(1e-4 * scale, min(0.02 * scale, 0.999), self.T, dtype=torch.float64)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
        self.betas = betas.float()
        self.alphas = alphas.float()
        self.abar = abar.float()
        self.sqrt_abar = abar.sqrt().float()
        self.sqrt_1m_abar = (1.0 - abar).sqrt().float()
        self.sqrt_recip_alpha = (1.0 / alphas.sqrt()).float()
        self.eps_coef = (betas / (1.0 - abar).sqrt()).float()  # beta_t / sqrt(1 - abar_t)
        self.sigma = betas.sqrt().float()  # sigma_t^2 = beta_t  (the "large variance" choice)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """Forward process in one jump: x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps."""
        a = self.sqrt_abar[t].view(-1, 1, 1, 1)
        b = self.sqrt_1m_abar[t].view(-1, 1, 1, 1)
        return a * x0 + b * eps


# ---------------------------------------------------------------------------
# Network: a tiny time-conditioned U-Net (28 -> 14 -> 28)
# ---------------------------------------------------------------------------
def _timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10_000.0) * torch.arange(half, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None, :]
    return torch.cat([args.sin(), args.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.c1(nn.functional.silu(self.n1(x)))
        h = h + self.t(temb)[:, :, None, None]
        h = self.c2(nn.functional.silu(self.n2(h)))
        return h + self.skip(x)


class DenoiseNet(nn.Module):
    """eps_theta(x_t, t): predicts the noise that was added to x_0."""

    def __init__(self, ch: int = BASE_CH):
        super().__init__()
        self.ch = ch
        tdim = ch * 4
        self.t_mlp = nn.Sequential(nn.Linear(ch, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv2d(1, ch, 3, padding=1)
        self.enc1 = ResBlock(ch, ch, tdim)
        self.down = nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1)
        self.enc2 = ResBlock(ch * 2, ch * 2, tdim)
        self.mid = ResBlock(ch * 2, ch * 2, tdim)
        self.up = nn.ConvTranspose2d(ch * 2, ch, 4, stride=2, padding=1)
        self.dec1 = ResBlock(ch * 2, ch, tdim)
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 1, 3, padding=1))

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        temb = self.t_mlp(_timestep_embedding(t, self.ch))
        h0 = self.inp(x)
        h1 = self.enc1(h0, temb)
        h2 = self.enc2(self.down(h1), temb)
        h2 = self.mid(h2, temb)
        u = self.up(h2)
        u = self.dec1(torch.cat([u, h1], dim=1), temb)
        return self.out(u)


@dataclass
class LoadedDDPM:
    net: DenoiseNet
    schedule: Schedule
    img_size: int
    timesteps: int


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def _to_tensor(images_uint8: np.ndarray) -> torch.Tensor:
    """[N, H, W] uint8 -> [N, 1, H, W] float32 in [-1, 1]."""
    x = torch.from_numpy(images_uint8.astype(np.float32) / 255.0)
    return (x * 2.0 - 1.0).unsqueeze(1)


def to_uint8(x_pm1: torch.Tensor) -> np.ndarray:
    """[N, 1, H, W] in [-1, 1] -> [N, H, W] uint8."""
    x01 = ((x_pm1.clamp(-1, 1) + 1.0) / 2.0).squeeze(1)
    return (x01.numpy() * 255.0).round().astype(np.uint8)


def _split(n: int, test_size: float, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = int(n * test_size)
    return idx[n_test:], idx[:n_test]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _heldout_loss(net: DenoiseNet, sch: Schedule, x: torch.Tensor, batch: int = 128) -> float:
    """Noise-prediction MSE on held-out images with FIXED noise + timesteps (deterministic)."""
    g = torch.Generator().manual_seed(12345)
    net.eval()
    total, n = 0.0, x.shape[0]
    with torch.no_grad():
        for s in range(0, n, batch):
            xb = x[s : s + batch]
            t = (torch.arange(s, s + xb.shape[0]) % sch.T).long()
            eps = torch.randn(xb.shape, generator=g)
            pred = net(sch.q_sample(xb, t, eps), t)
            total += float(((pred - eps) ** 2).mean().item()) * xb.shape[0]
    return total / n


def train_ddpm(
    images_uint8: np.ndarray,
    timesteps: int = DEFAULT_TIMESTEPS,
    epochs: int = 30,
    lr: float = 2e-3,
    batch_size: int = 64,
    seed: int = 0,
    test_size: float = 0.2,
) -> Tuple[Dict[str, float], bytes, List[float]]:
    """Train eps_theta with the simple loss. Returns ``(metrics, weights_bytes, loss_history)``.

    Fully seeded: the same ``(images, seed, hyper-parameters)`` give the same weights
    on the same machine. ``metrics`` holds the final-epoch training loss and the
    deterministic held-out loss (the convergence evidence).
    """
    train_idx, test_idx = _split(len(images_uint8), test_size)
    x_train = _to_tensor(images_uint8[train_idx])
    x_test = _to_tensor(images_uint8[test_idx])

    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = DenoiseNet()
    sch = Schedule(timesteps)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    steps_total = epochs * math.ceil(x_train.shape[0] / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps_total), eta_min=lr * 0.05)

    n = x_train.shape[0]
    history: List[float] = []
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g)
        epoch_loss = 0.0
        for s in range(0, n, batch_size):
            xb = x_train[perm[s : s + batch_size]]
            t = torch.randint(0, sch.T, (xb.shape[0],), generator=g)
            eps = torch.randn(xb.shape, generator=g)
            loss = nn.functional.mse_loss(net(sch.q_sample(xb, t, eps), t), eps)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            epoch_loss += loss.item() * xb.shape[0]
        history.append(epoch_loss / n)

    metrics = {
        "ddpm_train_loss": history[-1],
        "ddpm_loss": _heldout_loss(net, sch, x_test),
    }
    weights = serialize(net, timesteps)
    return metrics, weights, history


# ---------------------------------------------------------------------------
# (De)serialisation -- tensors + ints only, loaded with weights_only=True (no pickle RCE)
# ---------------------------------------------------------------------------
def serialize(net: DenoiseNet, timesteps: int, img_size: int = 28) -> bytes:
    buf = io.BytesIO()
    torch.save(
        {"state_dict": net.state_dict(), "timesteps": int(timesteps), "img_size": int(img_size), "ch": net.ch},
        buf,
    )
    return buf.getvalue()


def load(weights: bytes) -> LoadedDDPM:
    obj = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
    net = DenoiseNet(obj["ch"])
    net.load_state_dict(obj["state_dict"])
    net.eval()
    return LoadedDDPM(net, Schedule(obj["timesteps"]), obj["img_size"], obj["timesteps"])


def to_b64(weights: bytes) -> str:
    return base64.b64encode(weights).decode("ascii")


def from_b64(b64: str) -> bytes:
    return base64.b64decode(b64)


# ---------------------------------------------------------------------------
# Sampling  (reverse process)
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample(model: LoadedDDPM, seeds: Sequence[int]) -> np.ndarray:
    """Ancestral sampling; returns ``[len(seeds), H, W]`` uint8.

    Sample ``k`` uses only ``Generator().manual_seed(seeds[k])`` for its initial noise
    and every reverse-step noise, so its pixels do not depend on its batch-mates.
    """
    sch, size = model.schedule, model.img_size
    gens = [torch.Generator().manual_seed(int(s)) for s in seeds]

    def noise() -> torch.Tensor:
        return torch.stack([torch.randn(1, size, size, generator=g) for g in gens])

    x = noise()
    for t in reversed(range(sch.T)):
        tt = torch.full((x.shape[0],), t, dtype=torch.long)
        eps = model.net(x, tt)
        mean = sch.sqrt_recip_alpha[t] * (x - sch.eps_coef[t] * eps)
        x = mean + sch.sigma[t] * noise() if t > 0 else mean
    return to_uint8(x)
