# Model Card — GenStudio (VAE + DDPM)

## Model details
**Two generative models trained on the same seeded synthetic images** (see `DATASET_CARD.md`), compared head to head.

* **VAE** — MLP encoder → Gaussian posterior `q(z|x)=N(mu, sigma^2)` over a **2-D latent**; reparameterisation `z = mu + sigma*eps`; MLP decoder with
  sigmoid output (Bernoulli likelihood). Adam, minimising reconstruction BCE + KL to `N(0, I)` (i.e. maximising the ELBO). Hidden width 256. The 2-D latent is a
  *visualisation* choice (sliders, scatter), not a quality choice. Unsupervised; class labels are used only to colour the scatter and in tests.
* **DDPM** — time-conditioned U-Net (28→14→28, GroupNorm, residual blocks, sinusoidal time embedding, base 32 channels, ~294 k parameters). Linear beta schedule
  rescaled for `T=100`. Trained with the simple noise-prediction MSE (derivation: `docs/DERIVATIONS.md`), Adam + cosine LR, gradient clipping 1.0, seeded.
  Sampled with ancestral sampling (`sigma_t^2 = beta_t`). Sample `k` of a request uses seed `seed+k` and does not depend on its batch-mates.
* **Weights** are stored in Supabase `run_artifacts` (service-role only), serialised with `torch.save` and loaded with `weights_only=True`; the SHA-256 of the exact
  bytes is written into every provenance manifest.
* **Owner:** your team (add names). **Version:** 2.0 (VAE-only v1 superseded).

## Intended use
* **Primary:** demonstrating a generative-model *service*: train, sample, compare with FID/IS, and attach verifiable provenance to outputs, across three clouds.
* **Out of scope:** generating or evaluating real-world imagery; using outputs as evidence or presenting them as photographs; any safety-critical use.

## Data
Synthetic 28×28 shapes only (`DATASET_CARD.md`). Only generator parameters are persisted; no personal data.

## Metrics
* VAE: held-out per-image reconstruction BCE, KL, ELBO (posterior-mean decode, deterministic).
* DDPM: held-out noise-prediction MSE with fixed noise/timesteps (predict-zero baseline = 1.0); final train MSE for overfitting check.
* Both: **FID** and **Inception Score** via torch-fidelity (Inception-v3, TF-2015 weights) with 95 % bootstrap intervals and a real-vs-real noise floor, persisted to
  `evaluations` and `runs`. Methodology, a reference run (DDPM FID ≈ 110 vs VAE ≈ 262 at n=128) and per-metric failure modes are in the README.

## Privacy, provenance and what we log
* Every served sample is logged as **SHA-256 + 14×14 thumbnail + signed C2PA-style manifest**; never the raw sample bytes. Reconstructions log input hash + shape + error.
* No prompts, user identities or IPs are collected. Manifests are public (anon-readable) by design.
* What the manifest proves and does not prove: README → *Provenance*.

## Limitations
* Toy domain: will not generalise to natural images. VAE samples are blurry (2-D bottleneck + pixel likelihood); DDPM samples sometimes blend two shapes.
* FID/IS are miscalibrated for this domain and biased at small n; use them to *compare* runs at equal n, not as absolute quality.
* Watermark is fragile; manifests are not embedded in files; signer is a bare key (not an X.509/C2PA trust-list credential).
* DDPM sampling costs `T` network passes (≈ 0.15 s per sample on a laptop CPU, slower on free tiers).

## Ethical considerations
Named harm: **synthetic-media laundering** (fake evidence; real evidence dismissed as AI). Mitigations with explicit limits, governance controls and a Christian stewardship
reflection are in the README (*Ethics*). Plainly: this is a demonstration on synthetic shapes, not a validated image generator, and absence of a manifest is never evidence that an image is real.
