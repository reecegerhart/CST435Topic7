# Dataset Card — Synthetic Shapes (28×28)

## Summary
A procedurally generated set of 28×28 grayscale images in four classes: `horizontal` bar, `vertical` bar, `diagonal` line, filled `block`. Each
image is a clean shape (random position/thickness/size) plus Gaussian pixel noise (default σ = 0.1), clipped to [0, 1] and stored as `uint8`.
Source: `shared/data.py`. **No real photographs, no people, no personal data, no scraped content, no third-party licence.**

## Generation and reproducibility
`generate_images(n_rows, img_size, noise, seed)` is a pure function of its arguments (NumPy `default_rng(seed)`), so **only the parameters** are
stored in Supabase `datasets`; pixels are regenerated at train/eval time. The default dataset is `n_rows=1500, noise=0.1, seed=42`.
Split: a seeded permutation puts 80 % in training and 20 % held out (`_split`, seed 0) — the held-out part is the FID reference set and the DDPM/VAE test set.

## Intended use
Teaching and testing generative-model tooling (training, evaluation, provenance) where ground truth is known. **Not** a benchmark of real image generation.

## Known limitations and biases
* Four trivially separable classes; class prior is uniform by construction. No natural-image statistics — FID/IS from an ImageNet network are poorly calibrated here (see README).
* Shape position distributions are bounded by the generator (e.g. bars stay ≥ 3 px from the border), so models never see edge-hugging shapes.
* Gaussian noise only; no occlusion, blur or compression artefacts.

## What is and is not stored
Stored: generator parameters. Not stored: any generated pixel. Generated *samples from models* are registered by SHA-256 + 14×14 thumbnail only (see README → Data handling).
