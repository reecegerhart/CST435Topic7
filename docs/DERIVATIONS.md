# Derivations

## VAE: the ELBO
We want log p(x) = log ∫ p(x|z) p(z) dz, which is intractable. For any q(z|x):

log p(x) = log E_q[p(x|z)p(z)/q(z|x)] ≥ E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))   (Jensen)

The gap is exactly KL(q(z|x) ‖ p(z|x)) ≥ 0. The first term rewards reconstruction. The KL term regularises: it keeps codes near the prior, so that sampling z ~ N(0, I) decodes to sensible images.
With q = N(μ, diag σ²) and p = N(0, I): KL = ½ Σ (μ² + σ² − log σ² − 1).
Reparameterising z = μ + σε, ε ~ N(0, I), lets gradients reach μ and σ.

## DDPM forward process
q(x_t|x_{t−1}) = N(√(1−β_t) x_{t−1}, β_t I). Let α_t = 1−β_t and ᾱ_t = Π α_s. Merging independent Gaussians gives
x_t = √ᾱ_t x_0 + √(1−ᾱ_t) ε.
As ᾱ_T approaches 0, x_T approaches pure noise.

## Reverse process
p_θ(x_{t−1}|x_t) = N(μ_θ(x_t,t), σ_t² I), with σ_t² = β_t here.
The same variational bound on log p(x_0) splits into a prior term (no parameters), a reconstruction term, and for each t a KL between q(x_{t−1}|x_t,x_0) and p_θ. That posterior is Gaussian with mean
μ̃ = (x_t − β_t/√(1−ᾱ_t) · ε) / √α_t.
Choosing μ_θ of the same form, with ε_θ in place of ε, makes each KL
β_t² / (2σ_t² α_t (1−ᾱ_t)) · ‖ε − ε_θ(x_t,t)‖².

## Simple loss
Dropping that weight gives L = E_{t,x_0,ε} ‖ε − ε_θ(x_t,t)‖².
Intuition: add a known amount of noise and ask the network to say what was added. Dropping the weight puts relatively more emphasis on the harder, noisier steps.

Sampling: start at x_T ~ N(0, I) and repeat x_{t−1} = μ_θ + σ_t z (no noise on the last step).
