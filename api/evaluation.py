"""FID and Inception Score via torch-fidelity, with bootstrap confidence intervals.

Point estimates use torch-fidelity's own Inception-v3 ("inception-v3-compat", the
TF-2015 weights) and its ``fid_statistics_to_metric`` / ``isc_features_to_metric``.
Features are extracted ONCE per image set; bootstrap resamples then reuse them.

Bootstrap speed: for n << 2048 the covariances are rank-deficient, and
``tr sqrt(S1 S2)`` equals the nuclear norm of ``X1^T X2`` (X_i = centred features^T /
sqrt(n_i - 1)), an n1 x n2 SVD instead of a 2048^2 matrix square root. Unit-tested
against torch-fidelity on random features.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

FEAT_LAYER = "2048"
LOGITS_LAYER = "logits_unbiased"


class _U8Images(Dataset):
    """[N, H, W] uint8 grayscale -> uint8 [3, H, W] tensors (what torch-fidelity expects)."""

    def __init__(self, images: np.ndarray):
        self.t = torch.from_numpy(images).unsqueeze(1).repeat(1, 3, 1, 1).contiguous()

    def __len__(self) -> int:
        return self.t.shape[0]

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.t[i]


_extractor = None


def get_extractor():
    global _extractor
    if _extractor is None:
        from torch_fidelity.utils import create_feature_extractor

        _extractor = create_feature_extractor(
            "inception-v3-compat", [FEAT_LAYER, LOGITS_LAYER], cuda=False
        )
    return _extractor


def extract(images: np.ndarray, batch_size: int = 8) -> Dict[str, torch.Tensor]:
    from torch_fidelity.utils import get_featuresdict_from_dataset

    return get_featuresdict_from_dataset(
        _U8Images(images), get_extractor(), batch_size, cuda=False, save_cpu_ram=True, verbose=False
    )


def fid_from_features(f1: np.ndarray, f2: np.ndarray) -> float:
    """Reference FID through torch-fidelity itself."""
    from torch_fidelity.metric_fid import fid_features_to_statistics, fid_statistics_to_metric

    out = fid_statistics_to_metric(
        fid_features_to_statistics(torch.from_numpy(np.asarray(f1, dtype=np.float64))),
        fid_features_to_statistics(torch.from_numpy(np.asarray(f2, dtype=np.float64))),
        verbose=False,
    )
    return float(out["frechet_inception_distance"])


def fid_lowrank(f1: np.ndarray, f2: np.ndarray) -> float:
    """Exact FID via the nuclear-norm identity (fast when n << feature dim)."""
    f1, f2 = f1.astype(np.float64), f2.astype(np.float64)
    m1, m2 = f1.mean(0), f2.mean(0)
    x1 = (f1 - m1).T / np.sqrt(len(f1) - 1)
    x2 = (f2 - m2).T / np.sqrt(len(f2) - 1)
    tr_sqrt = np.linalg.svd(x1.T @ x2, compute_uv=False).sum()
    d = m1 - m2
    return float(d @ d + (x1**2).sum() + (x2**2).sum() - 2.0 * tr_sqrt)


def is_from_logits(logits: torch.Tensor) -> float:
    """Inception Score (single split) through torch-fidelity."""
    from torch_fidelity.metric_isc import isc_features_to_metric

    return float(isc_features_to_metric(logits, splits=1, shuffle=False)["inception_score_mean"])


def _ci(vals: List[float]) -> List[float]:
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def evaluate_model(
    real_feats: Dict[str, torch.Tensor],
    fake_images: np.ndarray,
    n_bootstrap: int = 20,
    seed: int = 0,
) -> Dict[str, object]:
    """FID(real, fake) and IS(fake) with percentile bootstrap 95% intervals."""
    fake = extract(fake_images)
    rf, ff = real_feats[FEAT_LAYER].numpy(), fake[FEAT_LAYER].numpy()
    fid = fid_from_features(rf, ff)
    isc = is_from_logits(fake[LOGITS_LAYER])
    rng = np.random.default_rng(seed)
    fids, iss = [], []
    for _ in range(n_bootstrap):
        ir = rng.integers(0, len(rf), len(rf))
        ifk = rng.integers(0, len(ff), len(ff))
        fids.append(fid_lowrank(rf[ir], ff[ifk]))
        iss.append(is_from_logits(fake[LOGITS_LAYER][torch.from_numpy(ifk)]))
    return {"fid": fid, "fid_ci": _ci(fids), "is_mean": isc, "is_ci": _ci(iss)}


def evaluate_run(
    real_images: np.ndarray,
    fakes: Dict[str, np.ndarray],
    n_bootstrap: int = 20,
    seed: int = 0,
) -> Dict[str, object]:
    """Evaluate every model in ``fakes`` against held-out ``real_images``.

    Also returns a real-vs-real FID (two disjoint real halves) as the noise floor: a
    model FID close to it is indistinguishable from "different real draws".
    """
    n = len(next(iter(fakes.values())))
    real = extract(real_images[: 2 * n] if len(real_images) >= 2 * n else real_images)
    ref = {k: v[:n] for k, v in real.items()}
    out: Dict[str, object] = {"n_samples": n, "n_bootstrap": n_bootstrap, "models": {}}
    for kind, imgs in fakes.items():
        out["models"][kind] = evaluate_model(ref, imgs, n_bootstrap, seed)
    rf = real[FEAT_LAYER].numpy()
    out["real_vs_real_fid"] = fid_from_features(rf[:n], rf[n : 2 * n]) if len(rf) >= 2 * n else None
    out["real_is"] = is_from_logits(real[LOGITS_LAYER][:n])
    return out
