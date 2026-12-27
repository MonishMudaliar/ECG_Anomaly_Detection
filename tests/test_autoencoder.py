import numpy as np
import pytest
import torch

from src.models import ConvAutoencoder, autoencoder_scores, reconstruct, squared_error
from src.train import load_model, save_model, train


def waves(n, seed=0):
    """Sine waves with random phase: simple signals that a small latent can describe."""
    rng = np.random.default_rng(seed)
    time = np.arange(1000)[None, :, None] / 100
    phase = rng.uniform(0, 2 * np.pi, size=(n, 1, 1))
    return np.repeat(np.sin(2 * np.pi * time + phase), 12, axis=2).astype(np.float32)


@pytest.mark.parametrize("latent", [8, 64])
def test_shapes(latent):
    model = ConvAutoencoder(latent)
    x = torch.randn(2, 12, 1000)
    assert model.encoder(x).shape == (2, latent)
    assert model(x).shape == x.shape


def test_training_learns_normals_and_scores_others_higher():
    model, history = train(
        waves(128), waves(32, 1), latent=8, max_epochs=8, batch_size=16, device="cpu"
    )
    assert history["val_loss"].min() < 0.5 * history["val_loss"].iloc[0]
    normal = squared_error(model, waves(16, 2)).mean(axis=(1, 2))
    odd = waves(16, 3)
    odd[:, 400:600] = 3.0
    error = squared_error(model, odd)
    assert error.mean(axis=(1, 2)).min() > normal.max()
    # The error is largest where the signal was changed, which is what the heatmaps rely on.
    assert error[:, 400:600].mean() > 2 * error[:, :400].mean()


def test_returned_model_is_the_best_epoch():
    x_val = waves(16, 1)
    model, history = train(waves(64), x_val, latent=4, max_epochs=6, batch_size=16, device="cpu")
    loss = squared_error(model, x_val).mean()
    assert loss == pytest.approx(history["val_loss"].min(), rel=1e-3)


def test_save_and_load_give_the_same_output(tmp_path):
    model = ConvAutoencoder(16)
    save_model(model, tmp_path / "model.pt")
    x = waves(3)
    np.testing.assert_allclose(
        reconstruct(load_model(tmp_path / "model.pt"), x), reconstruct(model, x)
    )


def test_reconstruction_does_not_depend_on_the_batch():
    model, x = ConvAutoencoder(16), waves(5)
    np.testing.assert_allclose(reconstruct(model, x)[:1], reconstruct(model, x[:1]), atol=1e-5)


def test_relative_score_ignores_signal_size():
    x = waves(4)
    error = (0.1 * x) ** 2
    small, large = autoencoder_scores(error, x), autoencoder_scores(9 * error, 3 * x)
    np.testing.assert_allclose(large["mse"], 9 * small["mse"], rtol=1e-5)
    np.testing.assert_allclose(large["relative"], small["relative"], rtol=1e-5)
