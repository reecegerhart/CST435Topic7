"""Pydantic request/response models shared by the API and (optionally) the UI.

The contract between the three clouds. "GenStudio" is a generative
sampling service: a **VAE** (2-D latent) and a **DDPM** (diffusion) trained on the same
synthetic images, compared with FID / Inception Score, with a signed provenance
manifest for every sample served. The *shape* of the contract follows
the base template; the fields swap classification metrics for VAE metrics
(reconstruction loss / KL / ELBO) and add the generative endpoints.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
class DatasetCreate(BaseModel):
    """Request body for POST /datasets."""

    name: str = Field(..., min_length=1, max_length=100)
    n_rows: int = Field(1500, ge=100, le=20_000)
    noise: float = Field(0.1, ge=0.0, le=1.0, description="Pixel noise std.")
    seed: int = Field(42, description="Seed for the synthetic image generator.")


class Dataset(BaseModel):
    """A dataset row as stored in Supabase."""

    id: int
    name: str
    n_rows: int
    img_size: int
    n_classes: int
    created_at: datetime


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
class TrainRequest(BaseModel):
    """Request body for POST /train."""

    dataset_id: int
    lr: float = Field(0.001, gt=0.0, description="Adam learning rate.")
    batch_size: int = Field(64, ge=1)
    epochs: int = Field(20, ge=1, le=500, description="VAE epochs.")
    ddpm_epochs: int = Field(30, ge=1, le=300)
    ddpm_timesteps: int = Field(100, ge=10, le=1000)
    seed: int = Field(0, description="Training seed (init, shuffling, noise) for both models.")


class VAEMetrics(BaseModel):
    recon_loss: float = Field(..., description="Per-image reconstruction BCE (held-out).")
    kl: float = Field(..., description="Per-image KL(q(z|x) || N(0, I)).")
    elbo: float = Field(..., description="Evidence lower bound = -(recon_loss + kl).")


class DDPMMetrics(BaseModel):
    ddpm_loss: float = Field(..., description="Held-out noise-prediction MSE (fixed noise/t).")
    ddpm_train_loss: float = Field(..., description="Final-epoch training MSE.")
    epochs: int
    timesteps: int


class Run(BaseModel):
    """A training-run row as stored in Supabase (metrics only)."""

    id: int
    dataset_id: int
    lr: float
    batch_size: int
    epochs: int
    recon_loss: float
    kl: float
    elbo: float
    created_at: datetime
    seed: Optional[int] = None
    ddpm_epochs: Optional[int] = None
    ddpm_timesteps: Optional[int] = None
    ddpm_loss: Optional[float] = None
    fid_vae: Optional[float] = None
    fid_ddpm: Optional[float] = None
    is_vae: Optional[float] = None
    is_ddpm: Optional[float] = None


class TrainResponse(BaseModel):
    run_id: int
    metrics: VAEMetrics
    ddpm: Optional[DDPMMetrics] = None


# ---------------------------------------------------------------------------
# Generation  (sample the prior, or decode a chosen latent point)
# ---------------------------------------------------------------------------
class GenerateRequest(BaseModel):
    run_id: int
    z: Optional[List[float]] = Field(
        None, description="Latent coordinates to decode; None samples z ~ N(0, I)."
    )
    seed: int = Field(0, description="Sampling seed when z is not given.")


class ImageResponse(BaseModel):
    run_id: int
    image_png: str = Field(..., description="base64 PNG of the decoded image.")
    z: List[float] = Field(..., description="The latent point that was decoded.")
    sample_id: Optional[str] = None
    image_sha256: Optional[str] = None
    persisted: bool = Field(False, description="Hash + thumbnail + manifest stored in Supabase.")


# ---------------------------------------------------------------------------
# Reconstruction  (encode a sample, then decode it)
# ---------------------------------------------------------------------------
class ReconstructRequest(BaseModel):
    run_id: int
    seed: int = Field(0, description="Seed for the generated input sample.")
    true_class: Optional[int] = Field(
        None, ge=0, description="Force the sample's class; None picks one at random."
    )


class ReconstructResponse(BaseModel):
    run_id: int
    input_png: str = Field(..., description="base64 PNG of the (synthetic) input.")
    recon_png: str = Field(..., description="base64 PNG of the reconstruction.")
    z: List[float] = Field(..., description="Posterior mean latent of the input.")
    recon_mse: float = Field(..., description="Mean squared reconstruction error.")
    image_sha256: str = Field(..., description="Hash of the input image (no pixels stored).")
    true_class: Optional[str] = None


# ---------------------------------------------------------------------------
# Interpolation  (walk a straight line between two latents)
# ---------------------------------------------------------------------------
class InterpolateRequest(BaseModel):
    run_id: int
    seed_a: int = Field(0, description="Seed for the first endpoint sample.")
    seed_b: int = Field(1, description="Seed for the second endpoint sample.")
    class_a: Optional[int] = Field(None, ge=0)
    class_b: Optional[int] = Field(None, ge=0)
    steps: int = Field(8, ge=2, le=32, description="Number of frames along the line.")


class InterpolateResponse(BaseModel):
    run_id: int
    frames: List[str] = Field(..., description="base64 PNGs from endpoint a to b.")
    z_a: List[float]
    z_b: List[float]


# ---------------------------------------------------------------------------
# Latent scatter  (encode a batch to visualise the latent space)
# ---------------------------------------------------------------------------
class LatentScatterRequest(BaseModel):
    run_id: int
    n_points: int = Field(200, ge=10, le=2000)
    seed: int = Field(123)


class LatentPoint(BaseModel):
    z: List[float]
    label: int
    class_name: str


class LatentScatterResponse(BaseModel):
    run_id: int
    points: List[LatentPoint]
    latent_dim: int


# ---------------------------------------------------------------------------
# DDPM sampling + provenance
# ---------------------------------------------------------------------------
class SampleDDPMRequest(BaseModel):
    run_id: int
    seed: int = Field(0, description="Sample k uses seed+k; fixed seed => identical pixels.")
    n: int = Field(1, ge=1, le=64)


class SampleItem(BaseModel):
    sample_id: str
    seed: int
    image_png: str = Field(..., description="base64 PNG (carries the LSB watermark).")
    image_sha256: str
    watermark_id: str
    persisted: bool
    manifest: Dict[str, Any] = Field(..., description="Signed C2PA-style manifest bundle.")


class SampleDDPMResponse(BaseModel):
    run_id: int
    timesteps: int
    samples: List[SampleItem]


class GalleryRequest(BaseModel):
    run_id: int
    n: int = Field(32, ge=32, le=64, description="Samples per model (>= 32).")
    seed: int = Field(0)


class GalleryResponse(BaseModel):
    run_id: int
    n: int
    real_png: str = Field(..., description="Grid of held-out REAL images (display only).")
    vae_png: str
    ddpm_png: str
    vae_sample_ids: List[str]
    ddpm_sample_ids: List[str]
    persisted: bool


class VerifyResponse(BaseModel):
    sample_id: str
    signature_valid: bool
    key_trusted: bool = Field(..., description="Signing key id matches a key THIS service trusts.")
    key_id: Optional[str]
    hash_matches_record: bool
    thumbnail_matches_record: bool
    reproduced: Optional[bool] = Field(None, description="Regenerated from params; hash equal? (None if not asked)")
    verdict: str
    manifest: Dict[str, Any]


class IdentifyRequest(BaseModel):
    image_png: str = Field(..., description="base64 PNG, 28x28 grayscale.")


class IdentifyResponse(BaseModel):
    watermark_id: str
    sha256: str
    matches: List[str] = Field(..., description="sample_ids whose watermark_id matches.")
    exact_hash_match: Optional[str] = Field(None, description="sample_id whose stored hash equals this image.")
    note: str


# ---------------------------------------------------------------------------
# Evaluation (FID / Inception Score)
# ---------------------------------------------------------------------------
class EvaluateRequest(BaseModel):
    run_id: int
    n_samples: int = Field(128, ge=16, le=1000)
    n_bootstrap: int = Field(20, ge=0, le=200)
    seed: int = Field(0)


class ModelEval(BaseModel):
    fid: float
    fid_ci: List[float]
    is_mean: float
    is_ci: List[float]


class EvaluateResponse(BaseModel):
    run_id: int
    n_samples: int
    n_bootstrap: int
    backend: str
    models: Dict[str, ModelEval]
    real_vs_real_fid: Optional[float] = None
    real_is: float
    persisted: bool


# ---------------------------------------------------------------------------
# Meta / Ops
# ---------------------------------------------------------------------------
class ClassesResponse(BaseModel):
    classes: List[str]
    n_classes: int


class Health(BaseModel):
    model_config = {"protected_namespaces": ()}

    status: str
    model_loader: bool
    supabase: bool
    provenance_key_id: Optional[str] = None
    signing_key_persistent: bool = False
    models_cached: int = 0


class Version(BaseModel):
    git_sha: str
    torch_version: str
    supabase_project_ref: Optional[str]
