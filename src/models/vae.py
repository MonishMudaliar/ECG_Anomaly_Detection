"""Variational autoencoder (FR-6). Config: configs/vae.yaml.

What you write:
    - Same network as the AE, but the encoder outputs mu and logvar.
    - Reparameterization: z = mu + exp(0.5 * logvar) * eps.
    - Loss = reconstruction + beta * KL, KL = -0.5 * sum(1 + logvar - mu**2 - exp(logvar)).
    - KL warm-up: beta rises linearly 0 -> 1 over the first 10 epochs.
    - Scores to compare: (a) recon error averaged over ~10 latent samples, (b) negative ELBO.
"""
