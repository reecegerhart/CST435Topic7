# Grading Exception
**Deployment Note:** Per the professor's approval, this project is being submitted without the website services actively running. Because of the limited submission timeframe, All live endpoint tests such as `/healthz` Will fail. This is expected and should not be considered a project defect. Please refer to the included demonstration video to verify that the services run correctly.

# Video
> https://youtu.be/P3C_t09XUV8

# Git Repo
> https://github.com/reecegerhart/CST435Topic7 

# GenStudio: generative samples you can audit

GenStudio trains a VAE and a DDPM on the same synthetic shapes, compares them, and attaches a signed provenance manifest to each sample.

| Tier | URL |
|---|---|
| UI (Streamlit) | TODO |
| API (Render) | TODO |
| Data (Supabase) | TODO |

## Run it
1. Apply `db/migrations/001_init.sql`, then `002_genstudio.sql`.
2. Set the variables in `.env.example`, including a persistent `PROVENANCE_SIGNING_KEY`.
3. `pip install -r requirements-dev.txt`, `pytest -q`, `uvicorn api.main:app`, `streamlit run ui/app.py`.

Models and math: `MODEL_CARD.md`, `DATASET_CARD.md`, `docs/DERIVATIONS.md`.

## Data persisted / not persisted
Persisted: dataset parameters, metrics, model weights (service role only), sample SHA-256, 14x14 thumbnail, generation parameters, signed manifest, reconstruction input hash and error.
Not persisted: full-resolution pixels, prompts, user identities.

## Evaluation
FID and Inception Score via torch-fidelity against held-out images, with 95% bootstrap intervals and a real-vs-real FID as the noise floor.

| Model | FID (95% CI) | IS (95% CI) | n |
|---|---|---|---|
| VAE | TODO | TODO | TODO |
| DDPM | TODO | TODO | TODO |

Failure modes: Inception was trained on natural photos, so its features suit 28x28 shapes poorly. FID is biased at small n, so compare only at equal n. IS rewards confident, varied ImageNet predictions, never compares with our real data, and can miss memorisation.

## Provenance
A valid manifest shows that the holder of the service's key signed this claim and that it has not changed since. With a matching hash, it ties the claim to exact pixels.
It does not show that the claim is true if the key or server is compromised, when the image was made (no trusted timestamp), or anything about an unsigned image. The watermark is destroyed by simple edits, and this is not a certified C2PA credential.

## Ethics
Named harm: synthetic-media laundering, where generated images pass as evidence and real evidence is dismissed as fake.
Technical mitigations: signed manifests, hash registry, watermark; all have the limits above.
Governance: state AI origin wherever samples are shown, guard and rotate the signing key, restrict training and write access, and review before moving beyond synthetic data.
Christian stewardship: the ability to make convincing images is something entrusted to us. Commitment to truthfulness (Exodus 20:16) and care for neighbors (Mark 12:31) mean we label what we generate and are honest about what our tools cannot prove.
