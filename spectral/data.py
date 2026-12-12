import gzip
import re
import zipfile
from pathlib import Path

import numpy as np
from sklearn import datasets

from spectral.config import DataConfig

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
NOISE = {"moons": 0.1, "circles": 0.05, "spirals": 0.06}


def spirals(n: int, arms: int, turns: float, noise: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """arms interleaved spirals"""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % arms
    t = np.sqrt(rng.uniform(0.15, 1.0, n)) * 2 * np.pi * turns     # sqrt: uniform density along the arm
    angle = t + 2 * np.pi * y / arms
    x = np.stack([t * np.cos(angle), t * np.sin(angle)], 1) / (2 * np.pi * turns)
    return x + noise * rng.standard_normal(x.shape), y


def coil20() -> tuple[np.ndarray, np.ndarray]:
    """COIL-20 dataset"""
    import matplotlib.image

    with zipfile.ZipFile(DATA_DIR / "coil-20-proc.zip") as z:
        names = sorted(n for n in z.namelist() if n.endswith(".png"))
        imgs = np.stack([matplotlib.image.imread(z.open(n), format="png") for n in names])
    y = np.array([int(re.search(r"obj(\d+)__", n).group(1)) - 1 for n in names])
    x = imgs.reshape(len(imgs), 32, 4, 32, 4).mean((2, 4)).reshape(len(imgs), -1)
    return x, y


def mnist_format(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """MNIST or Fashion-MNIST dataset"""
    def read(name: str, offset: int) -> np.ndarray:
        with gzip.open(folder / f"{name}.gz") as f:
            return np.frombuffer(f.read(), np.uint8, offset=offset)

    x = np.concatenate([read(f"{s}-images-idx3-ubyte", 16) for s in ("train", "t10k")]).reshape(-1, 784) / 255.0
    y = np.concatenate([read(f"{s}-labels-idx1-ubyte", 8) for s in ("train", "t10k")])
    return x, y


def make_dataset(cfg: DataConfig) -> tuple[np.ndarray, np.ndarray]:
    """(x, labels), x as float32 of shape (n, dim)"""
    if cfg.name in NOISE:
        n = cfg.n or 2000
        noise = NOISE[cfg.name] if cfg.noise is None else cfg.noise
        if cfg.name == "moons":
            x, y = datasets.make_moons(n, noise=noise, random_state=cfg.seed)
        elif cfg.name == "circles":
            x, y = datasets.make_circles(n, noise=noise, factor=0.5, random_state=cfg.seed)
        else:
            x, y = spirals(n, cfg.arms, cfg.turns, noise, cfg.seed)
    else:
        x, y = {"coil20": coil20, "fmnist": lambda: mnist_format(DATA_DIR),
                "mnist": lambda: mnist_format(DATA_DIR / "mnist")}[cfg.name]()
        if cfg.n and cfg.n < len(x):
            idx = np.sort(np.random.default_rng(cfg.seed).choice(len(x), cfg.n, replace=False))
            x, y = x[idx], y[idx]
    return x.astype(np.float32), y.astype(np.int32)
