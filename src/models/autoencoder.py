"""1-D convolutional autoencoder (FR-6). Config: configs/autoencoder.yaml.

What you write:
    - Encoder: Conv1d 12->32->64->128, kernel 7, stride 2, padding 3, BatchNorm, ReLU.
      Time axis 1000 -> 500 -> 250 -> 125. Flatten, Linear to latent (32-64).
    - Decoder: Linear back up, reshape, ConvTranspose1d mirror. Output length must be 1000.
    - Train on train strict normals; early-stop on val-normal loss (patience 10).
    - PyTorch input is (N, 12, 1000): transpose from the stored (N, 1000, 12).
    - Score = per-record MSE. Also save per-lead, per-time-step squared error for heatmaps.
    - Start with the smallest model that trains. Fixed seeds (NFR-3).
"""
