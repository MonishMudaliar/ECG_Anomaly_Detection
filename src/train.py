"""Train the convolutional autoencoder on training strict normals.

    python -m src.train                      # the final configuration, three seeds
    python -m src.train --sweep              # compare settings on validation, one seed each

Writes ``models/autoencoder_<tag>_seed<k>.pt`` and ``reports/training/<tag>_seed<k>.csv``.
"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.nn.functional import mse_loss

from src.data import ABNORMAL_CLASSES, ROOT, get_split
from src.models import ConvAutoencoder, pick_device, squared_error
from src.preprocess import load_processed

MODELS_DIR = ROOT / "models"
LOG_DIR = ROOT / "reports" / "training"
FINAL = {"latent": 32, "noise": 0.0, "tag": "final"}
SEEDS = (0, 1, 2)
SWEEP = [(latent, noise) for latent in (16, 32, 64) for noise in (0.0, 0.5)]


def normal_signals(split: str) -> np.ndarray:
    """Normalized signals of the analysed strict normals in one split, (N, time, lead)."""
    cohort, signals = load_processed()
    rows = get_split(cohort, split)
    ids = rows.index[rows["is_strict_normal"] & rows["analysed"]]
    return np.asarray(signals[np.sort(cohort.index.get_indexer(ids))])


@torch.no_grad()
def mean_loss(model: ConvAutoencoder, x: torch.Tensor, batch_size: int = 256) -> float:
    model.eval()
    total = sum(mse_loss(model(b), b, reduction="sum").item() for b in x.split(batch_size))
    return total / x.numel()


def train(
    x_train: np.ndarray,
    x_val: np.ndarray,
    *,
    latent: int,
    noise: float = 0.0,
    seed: int = 0,
    max_epochs: int = 200,
    patience: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str | None = None,
) -> tuple[ConvAutoencoder, pd.DataFrame]:
    """Return the model from the epoch with the lowest validation loss, and the loss history.

    ``noise`` is the standard deviation of Gaussian noise added to the training input only; the
    target stays clean (a denoising autoencoder).
    """
    device = device or pick_device()
    torch.manual_seed(seed)
    model = ConvAutoencoder(latent).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    # The whole set fits in memory (about 350 MB), so there is no need for a DataLoader.
    train_set = torch.from_numpy(x_train).transpose(1, 2).contiguous().to(device)
    val_set = torch.from_numpy(x_val).transpose(1, 2).contiguous().to(device)

    history = []
    best_loss, best_state, best_epoch = float("inf"), None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        for index in torch.randperm(len(train_set)).to(device).split(batch_size):
            clean = train_set[index]
            noisy = clean + noise * torch.randn_like(clean) if noise else clean
            loss = mse_loss(model(noisy), clean)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        val_loss = mean_loss(model, val_set)
        history.append({"epoch": epoch, "train_loss": total / len(train_set), "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    if best_state is None:
        raise RuntimeError("training diverged: the validation loss was never finite")
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def model_path(tag: str, seed: int) -> Path:
    return MODELS_DIR / f"autoencoder_{tag}_seed{seed}.pt"


def save_model(model: ConvAutoencoder, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"latent_dim": model.latent_dim, "state_dict": model.state_dict()}, path)


def load_model(path: Path, device: str = "cpu") -> ConvAutoencoder:
    """Load weights trained on any machine."""
    saved = torch.load(path, map_location=device, weights_only=True)
    model = ConvAutoencoder(saved["latent_dim"]).to(device)
    model.load_state_dict(saved["state_dict"])
    return model.eval()


def sweep(x_train: np.ndarray, x_val: np.ndarray) -> pd.DataFrame:
    """Validation loss and AUROC for each setting in SWEEP, written as each one finishes."""
    cohort, signals = load_processed()
    val = get_split(cohort, "val")
    val = val[val["is_strict_normal"] | val["is_abnormal"]]
    val = val[val["analysed"]].sort_index()
    x = np.asarray(signals[cohort.index.get_indexer(val.index)])
    rows = []
    for latent, noise in SWEEP:
        model, history = train(x_train, x_val, latent=latent, noise=noise)
        scores = squared_error(model, x).mean(axis=(1, 2))
        row = {"latent": latent, "noise": noise, "best_epoch": history["val_loss"].idxmin() + 1}
        row["val_loss"] = history["val_loss"].min()
        for name in ("any abnormal", *ABNORMAL_CLASSES):
            sick = val["is_abnormal"] if name == "any abnormal" else val["is_abnormal"] & val[name]
            keep = (val["is_strict_normal"] | sick).to_numpy()
            row[name] = roc_auc_score(sick[keep], scores[keep])
        rows.append(row)
        print({k: round(float(v), 3) for k, v in row.items()}, flush=True)
        pd.DataFrame(rows).to_csv(LOG_DIR / "sweep.csv", index=False, float_format="%.4f")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--latent", type=int, default=FINAL["latent"])
    parser.add_argument("--noise", type=float, default=FINAL["noise"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--tag", default=FINAL["tag"])
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()

    x_train, x_val = normal_signals("train"), normal_signals("val")
    print(f"{len(x_train)} train and {len(x_val)} validation normals on {pick_device()}")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if args.sweep:
        sweep(x_train, x_val)
        return
    for seed in args.seeds:
        start = time.perf_counter()
        model, history = train(
            x_train,
            x_val,
            latent=args.latent,
            noise=args.noise,
            seed=seed,
            max_epochs=args.max_epochs,
        )
        save_model(model, model_path(args.tag, seed))
        history.to_csv(LOG_DIR / f"{args.tag}_seed{seed}.csv", index=False, float_format="%.6f")
        best = history.loc[history["val_loss"].idxmin()]
        print(
            f"{args.tag} seed {seed}: best epoch {best['epoch']:.0f} of {len(history)}, "
            f"validation loss {best['val_loss']:.4f}, {time.perf_counter() - start:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
