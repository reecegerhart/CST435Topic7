"""FastAPI model service -- Cloud #2 (deployed on Render.com).

GenStudio: a generative sampling service with a provenance story.

  * trains a VAE (2-D latent) and a DDPM (diffusion) on the same synthetic images,
  * serves samples from both, each with a content hash, a 14x14 thumbnail and a
    signed C2PA-style manifest (hashes + thumbnails persisted, never raw sample bytes),
  * evaluates both with FID / Inception Score (torch-fidelity) + bootstrap intervals,
  * degrades gracefully: a Supabase outage returns 503 (never a crash), samples from
    already-loaded models keep flowing, heavy jobs are capped (503 + Retry-After).

No UI code here and no business logic in the UI -- separation of concerns across clouds.
"""
from __future__ import annotations

import base64
import hashlib
import io
import logging
import os
import subprocess
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from api import db, ddpm, provenance as prov, samples as samples_mod, training as vae_mod
from shared.data import CLASS_NAMES, IMG_SIZE, N_CLASSES, generate_images, generate_one
from shared.schemas import (
    ClassesResponse, Dataset, DatasetCreate, DDPMMetrics, EvaluateRequest, EvaluateResponse,
    GalleryRequest, GalleryResponse, GenerateRequest, Health, IdentifyRequest, IdentifyResponse,
    ImageResponse, InterpolateRequest, InterpolateResponse, LatentPoint, LatentScatterRequest,
    LatentScatterResponse, ModelEval, ReconstructRequest, ReconstructResponse, Run,
    SampleDDPMRequest, SampleDDPMResponse, SampleItem, TrainRequest, TrainResponse, VAEMetrics,
    VerifyResponse, Version,
)

log = logging.getLogger("genstudio")
EVAL_BACKEND = "torch-fidelity/inception-v3-compat"


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Startup must never fail because a dependency is down: log and keep serving."""
    threads = os.environ.get("TORCH_NUM_THREADS")
    if threads:
        torch.set_num_threads(int(threads))
    signer = prov.get_signer()
    if not signer.persistent:
        log.warning("PROVENANCE_SIGNING_KEY not set: using an EPHEMERAL signing key (dev only).")
    log.info("provenance key_id=%s db_up=%s", signer.key_id, db.ping() if _db_configured() else "unconfigured")
    yield


app = FastAPI(
    title="GenStudio API",
    description="VAE + DDPM sampling service with FID/IS evaluation and signed provenance manifests.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


def _db_configured() -> bool:
    return bool(os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_KEY"))


@app.exception_handler(db.DatabaseUnavailable)
async def _db_down(_: Request, exc: db.DatabaseUnavailable):
    log.error("database unavailable: %s", exc)
    return JSONResponse(
        status_code=503,
        content={"detail": "Database temporarily unavailable; retry shortly.", "retryable": True},
        headers={"Retry-After": "5"},
    )


# ---------------------------------------------------------------------------
# Back-pressure: cap concurrent heavy jobs so a small instance degrades, not dies.
# ---------------------------------------------------------------------------
_heavy = threading.BoundedSemaphore(int(os.environ.get("MAX_HEAVY_JOBS", "2")))


@contextmanager
def heavy_job():
    if not _heavy.acquire(timeout=float(os.environ.get("HEAVY_WAIT_S", "2"))):
        raise HTTPException(503, "Server busy with other jobs; retry shortly.", headers={"Retry-After": "10"})
    try:
        yield
    finally:
        _heavy.release()


# ---------------------------------------------------------------------------
# Model cache: weights are immutable per (run, kind), so cache loaded models. After the
# first request a model keeps serving even if Supabase is down.
# ---------------------------------------------------------------------------
@dataclass
class Entry:
    kind: str
    loaded: Any
    info: Dict[str, Any]
    dataset: Dict[str, Any]


_cache: "OrderedDict[tuple, Entry]" = OrderedDict()
_cache_lock = threading.Lock()
CACHE_MAX = int(os.environ.get("MODEL_CACHE_MAX", "6"))


def clear_model_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _entry(run_id: int, kind: str) -> Entry:
    key = (run_id, kind)
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    b64 = db.get_run_artifact(run_id, kind)
    if b64 is None:
        raise HTTPException(404, f"run_id {run_id} has no '{kind}' model")
    run, weights = db.get_run(run_id), base64.b64decode(b64)
    dataset = db.get_dataset(run["dataset_id"]) if run else None
    if run is None or dataset is None:
        raise HTTPException(404, "run_id not found")
    loaded = ddpm.load(weights) if kind == "ddpm" else vae_mod.load(weights)
    info = {
        "kind": kind,
        "run_id": run_id,
        "dataset_id": run["dataset_id"],
        "weights_sha256": hashlib.sha256(weights).hexdigest(),
        "architecture": f"UNet-ch{ddpm.BASE_CH}-T{loaded.timesteps}" if kind == "ddpm" else "MLP-VAE-2d",
        "train_seed": run.get("seed"),
    }
    entry = Entry(kind, loaded, info, dataset)
    with _cache_lock:
        _cache[key] = entry
        while len(_cache) > CACHE_MAX:
            _cache.popitem(last=False)
    return entry


def _persist(records: List[Dict[str, Any]]) -> bool:
    try:
        db.insert_samples([r["sample"] for r in records], [r["manifest"] for r in records])
        return True
    except db.DatabaseUnavailable as exc:
        log.warning("sample persistence skipped (db down): %s", exc)
        return False


def _item(r: Dict[str, Any], seed: int, persisted: bool) -> SampleItem:
    return SampleItem(
        sample_id=r["sample"]["sample_id"], seed=seed, image_png=r["png_b64"],
        image_sha256=r["sample"]["image_sha256"], watermark_id=r["sample"]["watermark_id"],
        persisted=persisted, manifest=r["bundle"],
    )


def _grid_png(images: np.ndarray, ncols: int = 8, scale: int = 3) -> str:
    rows = []
    for i in range(0, len(images), ncols):
        chunk = list(images[i : i + ncols])
        chunk += [np.zeros_like(images[0])] * (ncols - len(chunk))
        rows.append(np.concatenate([np.pad(c, 1, constant_values=60) for c in chunk], axis=1))
    grid = np.kron(np.concatenate(rows, axis=0), np.ones((scale, scale), dtype=np.uint8))
    buf = io.BytesIO()
    Image.fromarray(grid, "L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _git_sha() -> str:
    if os.environ.get("RENDER_GIT_COMMIT"):
        return os.environ["RENDER_GIT_COMMIT"][:7]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def _project_ref() -> Optional[str]:
    url = os.environ.get("SUPABASE_URL", "")
    return url.split("//", 1)[1].split(".", 1)[0] if url.startswith("https://") else None


def _sample(seed: int, true_class: Optional[int]):
    kind = true_class if (true_class is None or true_class < N_CLASSES) else None
    return generate_one(img_size=IMG_SIZE, noise=0.1, seed=seed, kind=kind)


def _heldout_real(dataset: Dict[str, Any]) -> np.ndarray:
    images, _ = generate_images(dataset["n_rows"], img_size=dataset["img_size"], noise=dataset["noise"], seed=dataset["seed"])
    _, test_idx = ddpm._split(len(images), 0.2)
    return images[test_idx]


# ---------------------------------------------------------------------------
# datasets / training
# ---------------------------------------------------------------------------
@app.post("/datasets", response_model=Dataset, tags=["datasets"])
def create_dataset(req: DatasetCreate) -> Dataset:
    row = db.insert_dataset(name=req.name, n_rows=req.n_rows, img_size=IMG_SIZE, n_classes=N_CLASSES, noise=req.noise, seed=req.seed)
    return Dataset(**{k: row[k] for k in Dataset.model_fields})


@app.post("/train", response_model=TrainResponse, tags=["training"])
def train(req: TrainRequest) -> TrainResponse:
    """Train the VAE and the DDPM on the same seeded dataset; persist one run, two artifacts."""
    dataset = db.get_dataset(req.dataset_id)
    if dataset is None:
        raise HTTPException(404, "dataset_id not found")
    with heavy_job():
        vae_metrics, vae_w, _ = vae_mod.train_vae(
            n_rows=dataset["n_rows"], img_size=dataset["img_size"], noise=dataset["noise"],
            seed=dataset["seed"], lr=req.lr, batch_size=req.batch_size, epochs=req.epochs, train_seed=req.seed,
        )
        images, _ = generate_images(dataset["n_rows"], img_size=dataset["img_size"], noise=dataset["noise"], seed=dataset["seed"])
        d_metrics, d_w, _ = ddpm.train_ddpm(
            images, timesteps=req.ddpm_timesteps, epochs=req.ddpm_epochs, batch_size=req.batch_size, seed=req.seed,
        )
    run = db.insert_run(
        dataset_id=req.dataset_id, lr=req.lr, batch_size=req.batch_size, epochs=req.epochs, metrics=vae_metrics,
        artifacts={"vae": base64.b64encode(vae_w).decode(), "ddpm": ddpm.to_b64(d_w)},
        extra={"seed": req.seed, "ddpm_epochs": req.ddpm_epochs, "ddpm_timesteps": req.ddpm_timesteps, "ddpm_loss": d_metrics["ddpm_loss"]},
    )
    return TrainResponse(
        run_id=run["id"], metrics=VAEMetrics(**vae_metrics),
        ddpm=DDPMMetrics(ddpm_loss=d_metrics["ddpm_loss"], ddpm_train_loss=d_metrics["ddpm_train_loss"], epochs=req.ddpm_epochs, timesteps=req.ddpm_timesteps),
    )


def _run_model(row: dict) -> Run:
    return Run(**{k: row.get(k) for k in Run.model_fields if k in row})


@app.get("/runs/{run_id}", response_model=Run, tags=["training"])
def get_run(run_id: int) -> Run:
    row = db.get_run(run_id)
    if row is None:
        raise HTTPException(404, "run_id not found")
    return _run_model(row)


@app.get("/runs", response_model=list[Run], tags=["training"])
def list_runs() -> list[Run]:
    return [_run_model(r) for r in db.latest_runs(limit=50)]


# ---------------------------------------------------------------------------
# VAE: generate / reconstruct / interpolate / latent scatter
# ---------------------------------------------------------------------------
@app.post("/generate", response_model=ImageResponse, tags=["generate"])
def generate(req: GenerateRequest) -> ImageResponse:
    """Decode a chosen latent point (or a prior sample); the result carries provenance."""
    e = _entry(req.run_id, "vae")
    z = list(req.z[: e.loaded.latent_dim]) if req.z is not None else vae_mod.z_for_seed(e.loaded, req.seed)
    params = {"z": z} if req.z is not None else {"z": z, "seed": req.seed}
    rec = samples_mod.make_record(run_id=req.run_id, model_kind="vae", params=params, gray_raw=vae_mod.decode_gray(e.loaded, z), model_info=e.info)
    persisted = _persist([rec])
    return ImageResponse(run_id=req.run_id, image_png=rec["png_b64"], z=z, sample_id=rec["sample"]["sample_id"], image_sha256=rec["sample"]["image_sha256"], persisted=persisted)


@app.post("/reconstruct", response_model=ReconstructResponse, tags=["reconstruct"])
def reconstruct(req: ReconstructRequest) -> ReconstructResponse:
    """Encode a synthetic sample and decode it. Only hash + shape + error are logged."""
    e = _entry(req.run_id, "vae")
    gray, label = _sample(req.seed, req.true_class)
    result = vae_mod.reconstruct(e.loaded, gray)
    sha = hashlib.sha256(gray.tobytes()).hexdigest()
    db.insert_image_metadata(run_id=req.run_id, sha256=sha, width=int(gray.shape[1]), height=int(gray.shape[0]), recon_mse=result["recon_mse"])
    return ReconstructResponse(run_id=req.run_id, image_sha256=sha, true_class=CLASS_NAMES[label], **result)


@app.post("/interpolate", response_model=InterpolateResponse, tags=["interpolate"])
def interpolate(req: InterpolateRequest) -> InterpolateResponse:
    e = _entry(req.run_id, "vae")
    a, _ = _sample(req.seed_a, req.class_a)
    b, _ = _sample(req.seed_b, req.class_b)
    return InterpolateResponse(run_id=req.run_id, **vae_mod.interpolate(e.loaded, a, b, req.steps))


@app.post("/latent_scatter", response_model=LatentScatterResponse, tags=["latent"])
def latent_scatter(req: LatentScatterRequest) -> LatentScatterResponse:
    e = _entry(req.run_id, "vae")
    images, labels = generate_images(req.n_points, img_size=IMG_SIZE, noise=0.1, seed=req.seed)
    coords = vae_mod.latent_coords(e.loaded, images)
    pts = [LatentPoint(z=z, label=int(l), class_name=CLASS_NAMES[int(l)]) for z, l in zip(coords, labels)]
    return LatentScatterResponse(run_id=req.run_id, points=pts, latent_dim=len(coords[0]) if coords else 0)


# ---------------------------------------------------------------------------
# DDPM sampling  (deterministic under a fixed seed)
# ---------------------------------------------------------------------------
@app.post("/sample_ddpm", response_model=SampleDDPMResponse, tags=["generate"])
def sample_ddpm(req: SampleDDPMRequest) -> SampleDDPMResponse:
    """Run the reverse diffusion chain. Sample k uses seed+k; same seed => identical pixels."""
    e = _entry(req.run_id, "ddpm")
    seeds = [req.seed + k for k in range(req.n)]
    with heavy_job():
        grays = ddpm.sample(e.loaded, seeds)
    recs = [
        samples_mod.make_record(run_id=req.run_id, model_kind="ddpm", params={"seed": s, "timesteps": e.loaded.timesteps}, gray_raw=g, model_info=e.info)
        for s, g in zip(seeds, grays)
    ]
    persisted = _persist(recs)
    return SampleDDPMResponse(run_id=req.run_id, timesteps=e.loaded.timesteps, samples=[_item(r, s, persisted) for r, s in zip(recs, seeds)])


# ---------------------------------------------------------------------------
# Side-by-side gallery  (>= 32 samples per model) and evaluation
# ---------------------------------------------------------------------------
@app.post("/gallery", response_model=GalleryResponse, tags=["evaluate"])
def gallery(req: GalleryRequest) -> GalleryResponse:
    ev, ed = _entry(req.run_id, "vae"), _entry(req.run_id, "ddpm")
    seeds = [req.seed + k for k in range(req.n)]
    with heavy_job():
        d_gray = ddpm.sample(ed.loaded, seeds)
    v_gray = [vae_mod.decode_gray(ev.loaded, vae_mod.z_for_seed(ev.loaded, s)) for s in seeds]
    recs = [
        samples_mod.make_record(run_id=req.run_id, model_kind="vae", params={"z": vae_mod.z_for_seed(ev.loaded, s), "seed": s}, gray_raw=g, model_info=ev.info)
        for s, g in zip(seeds, v_gray)
    ] + [
        samples_mod.make_record(run_id=req.run_id, model_kind="ddpm", params={"seed": s, "timesteps": ed.loaded.timesteps}, gray_raw=g, model_info=ed.info)
        for s, g in zip(seeds, d_gray)
    ]
    persisted = _persist(recs)
    vr, dr = recs[: req.n], recs[req.n :]
    real = _heldout_real(ed.dataset)[: req.n]
    return GalleryResponse(
        run_id=req.run_id, n=req.n, real_png=_grid_png(real),
        vae_png=_grid_png(np.stack([r["gray"] for r in vr])), ddpm_png=_grid_png(np.stack([r["gray"] for r in dr])),
        vae_sample_ids=[r["sample"]["sample_id"] for r in vr], ddpm_sample_ids=[r["sample"]["sample_id"] for r in dr],
        persisted=persisted,
    )


@app.post("/evaluate", response_model=EvaluateResponse, tags=["evaluate"])
def evaluate(req: EvaluateRequest) -> EvaluateResponse:
    """FID + Inception Score (torch-fidelity) for both models vs held-out real images."""
    from api import evaluation

    ev, ed = _entry(req.run_id, "vae"), _entry(req.run_id, "ddpm")
    real = _heldout_real(ed.dataset)
    n = min(req.n_samples, len(real) // 2)
    if n < 16:
        raise HTTPException(400, "dataset too small to evaluate: need >= 32 held-out images")
    seeds = [10_000 + req.seed + k for k in range(n)]  # disjoint from gallery/demo seeds
    with heavy_job():
        d = np.concatenate([ddpm.sample(ed.loaded, seeds[i : i + 32]) for i in range(0, n, 32)])
        v = np.stack([vae_mod.decode_gray(ev.loaded, vae_mod.z_for_seed(ev.loaded, s)) for s in seeds])
        res = evaluation.evaluate_run(real, {"vae": v, "ddpm": d}, n_bootstrap=req.n_bootstrap, seed=req.seed)
    models = {k: ModelEval(**m) for k, m in res["models"].items()}
    persisted = True
    try:
        db.insert_evaluations([
            {
                "run_id": req.run_id, "model_kind": k, "n_samples": n, "n_bootstrap": req.n_bootstrap, "eval_seed": req.seed,
                "backend": EVAL_BACKEND, "fid": m.fid, "fid_ci_low": m.fid_ci[0], "fid_ci_high": m.fid_ci[1],
                "is_mean": m.is_mean, "is_ci_low": m.is_ci[0], "is_ci_high": m.is_ci[1], "real_vs_real_fid": res["real_vs_real_fid"],
            }
            for k, m in models.items()
        ])
        db.update_run(req.run_id, {"fid_vae": models["vae"].fid, "fid_ddpm": models["ddpm"].fid, "is_vae": models["vae"].is_mean, "is_ddpm": models["ddpm"].is_mean})
    except db.DatabaseUnavailable:
        persisted = False
    return EvaluateResponse(
        run_id=req.run_id, n_samples=n, n_bootstrap=req.n_bootstrap, backend=EVAL_BACKEND, models=models,
        real_vs_real_fid=res["real_vs_real_fid"], real_is=res["real_is"], persisted=persisted,
    )


# ---------------------------------------------------------------------------
# Provenance / audit
# ---------------------------------------------------------------------------
def _trusted_key_ids() -> List[str]:
    extra = [k for k in os.environ.get("TRUSTED_KEY_IDS", "").split(",") if k]
    return [prov.get_signer().key_id, *extra]


@app.get("/provenance/public_key", tags=["provenance"])
def public_key() -> Dict[str, Any]:
    s = prov.get_signer()
    return {"key_id": s.key_id, "public_key": s.public_b64, "alg": "Ed25519", "persistent": s.persistent}


@app.get("/samples/{sample_id}", tags=["provenance"])
def get_sample(sample_id: str) -> Dict[str, Any]:
    s, m = db.get_sample(sample_id), db.get_manifest(sample_id)
    if s is None or m is None:
        raise HTTPException(404, "sample_id not found")
    return {"sample": s, "manifest": m["manifest"]}


def _reproduce(sample: Dict[str, Any]) -> bool:
    e = _entry(sample["run_id"], sample["model_kind"])
    p = sample["params"]
    raw = ddpm.sample(e.loaded, [p["seed"]])[0] if sample["model_kind"] == "ddpm" else vae_mod.decode_gray(e.loaded, p["z"])
    marked = prov.embed_watermark(raw, sample["watermark_id"])
    return hashlib.sha256(marked.tobytes()).hexdigest() == sample["image_sha256"]


@app.get("/samples/{sample_id}/verify", response_model=VerifyResponse, tags=["provenance"])
def verify_sample(sample_id: str, reproduce: bool = False) -> VerifyResponse:
    """Verify the signature, cross-check the manifest against the stored row, optionally regenerate."""
    s, m = db.get_sample(sample_id), db.get_manifest(sample_id)
    if s is None or m is None:
        raise HTTPException(404, "sample_id not found")
    bundle = m["manifest"]
    v = prov.verify_bundle(bundle, _trusted_key_ids())
    claim = bundle.get("claim", {})
    hash_ok = prov.assertion(claim, "c2pa.hash.data").get("hash") == s["image_sha256"]
    thumb_ok = prov.assertion(claim, "genstudio.thumbnail").get("sha256") == hashlib.sha256(base64.b64decode(s["thumb_png_b64"])).hexdigest()
    repro = _reproduce(s) if reproduce else None
    if not v["signature_valid"]:
        verdict = "INVALID: signature does not verify -- manifest was altered or forged."
    elif not (hash_ok and thumb_ok):
        verdict = "MISMATCH: valid signature, but the stored sample row disagrees with the signed claim."
    elif not v["key_trusted"]:
        verdict = "UNTRUSTED KEY: signature is valid but the key is not one this service trusts."
    else:
        verdict = "VALID: signed by this service's key; the claim matches the stored hash and thumbnail."
    return VerifyResponse(
        sample_id=sample_id, signature_valid=v["signature_valid"], key_trusted=v["key_trusted"], key_id=v["key_id"],
        hash_matches_record=hash_ok, thumbnail_matches_record=thumb_ok, reproduced=repro, verdict=verdict, manifest=bundle,
    )


@app.post("/audit/identify", response_model=IdentifyResponse, tags=["provenance"])
def identify(req: IdentifyRequest) -> IdentifyResponse:
    """Given a PNG, recover its LSB watermark and look the sample up (soft binding)."""
    try:
        gray = np.asarray(Image.open(io.BytesIO(base64.b64decode(req.image_png))).convert("L"), dtype=np.uint8)
    except Exception:
        raise HTTPException(400, "image_png is not a decodable image")
    if gray.size < prov.WATERMARK_BITS:
        raise HTTPException(400, "image too small to carry a watermark")
    wm, sha = prov.extract_watermark(gray), hashlib.sha256(gray.tobytes()).hexdigest()
    rows = db.find_samples_by_watermark(wm)
    exact = next((r["sample_id"] for r in rows if r["image_sha256"] == sha), None)
    note = (
        "Exact pixel match to a registered sample." if exact
        else "Watermark found in the registry but pixels differ (image was edited, resized or re-encoded)." if rows
        else "No registered sample. Absence of a watermark does NOT prove an image is real or not AI-made."
    )
    return IdentifyResponse(watermark_id=wm, sha256=sha, matches=[r["sample_id"] for r in rows], exact_hash_match=exact, note=note)


# ---------------------------------------------------------------------------
# meta / ops
# ---------------------------------------------------------------------------
@app.get("/classes", response_model=ClassesResponse, tags=["meta"])
def classes() -> ClassesResponse:
    return ClassesResponse(classes=CLASS_NAMES, n_classes=N_CLASSES)


@app.get("/healthz", response_model=Health, tags=["ops"])
def healthz() -> Health:
    """Always 200 while the process can serve: a Supabase blip must not make Render kill us."""
    supabase_ok = db.ping()
    model_ok = torch.tensor([1.0]).sum().item() == 1.0
    s = prov.get_signer()
    return Health(
        status="ok" if (supabase_ok and model_ok) else "degraded", model_loader=model_ok, supabase=supabase_ok,
        provenance_key_id=s.key_id, signing_key_persistent=s.persistent, models_cached=len(_cache),
    )


@app.get("/version", response_model=Version, tags=["ops"])
def version() -> Version:
    return Version(git_sha=_git_sha(), torch_version=torch.__version__, supabase_project_ref=_project_ref())
