"""Anomaly detectors. Every detector returns scores where higher means more abnormal."""

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.data import LEADS, N_SAMPLES

SEED = 42


def fit_isolation_forest(normals: pd.DataFrame, seed: int = SEED) -> Pipeline:
    """Fit imputation, scaling and the forest on the features of training strict normals."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        IsolationForest(n_estimators=300, max_samples=256, random_state=seed),
    ).fit(normals)


def anomaly_score(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    return -model.score_samples(features)


class ConvAutoencoder(nn.Module):
    """1-D convolutional autoencoder for (batch, 12, 1000) normalized ECGs.

    Three stride-2 convolutions shrink time 1000 -> 500 -> 250 -> 125, and a linear layer squeezes
    the result into ``latent_dim`` numbers. The decoder mirrors this. ``output_padding=1`` makes
    each transposed convolution exactly double the length, so the output is again 1000 samples.
    """

    def __init__(self, latent_dim: int = 32, channels: tuple[int, ...] = (32, 64, 128)) -> None:
        super().__init__()
        sizes = (len(LEADS), *channels)
        self.latent_dim = latent_dim
        self.encoded_shape = (channels[-1], N_SAMPLES // 2 ** len(channels))
        n_encoded = self.encoded_shape[0] * self.encoded_shape[1]

        encoder: list[nn.Module] = []
        for a, b in zip(sizes[:-1], sizes[1:], strict=True):
            encoder += [nn.Conv1d(a, b, 7, stride=2, padding=3), nn.BatchNorm1d(b), nn.ReLU()]
        self.encoder = nn.Sequential(*encoder, nn.Flatten(), nn.Linear(n_encoded, latent_dim))

        decoder: list[nn.Module] = [nn.Linear(latent_dim, n_encoded)]
        decoder.append(nn.Unflatten(1, self.encoded_shape))
        for a, b in zip(sizes[:0:-1], sizes[-2::-1], strict=True):
            decoder.append(nn.ConvTranspose1d(a, b, 7, stride=2, padding=3, output_padding=1))
            decoder += [nn.BatchNorm1d(b), nn.ReLU()]
        self.decoder = nn.Sequential(*decoder[:-2])  # no BatchNorm or ReLU on the output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def reconstruct(model: nn.Module, signals: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Reconstruct normalized (N, time, 12) signals; returns the same shape."""
    model.eval()
    device = next(model.parameters()).device
    parts = []
    for start in range(0, len(signals), batch_size):
        batch = torch.from_numpy(np.array(signals[start : start + batch_size], dtype=np.float32))
        output = model(batch.to(device).transpose(1, 2)).transpose(1, 2)
        parts.append(output.cpu().numpy())
    return np.concatenate(parts)


def squared_error(model: nn.Module, signals: np.ndarray) -> np.ndarray:
    """Squared error per record, time step and lead. Its mean per record is the anomaly score."""
    return (np.asarray(signals) - reconstruct(model, signals)) ** 2


def autoencoder_scores(error: np.ndarray, signals: np.ndarray) -> pd.DataFrame:
    """Record scores from the squared error of ``signals``.

    - ``mse``: mean squared error, the main score. It also grows with the size of the signal.
    - ``relative``: the same divided by the signal's own mean square, so size cancels out.
    """
    mse = error.mean(axis=(1, 2))
    power = (np.asarray(signals) ** 2).mean(axis=(1, 2))
    return pd.DataFrame({"mse": mse, "relative": mse / power})
