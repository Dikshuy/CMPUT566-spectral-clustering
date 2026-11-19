import numpy as np
from sklearn import datasets

from spectral.config import DataConfig

NOISE = {"moons": 0.1, "spirals": 0.06}


def spirals(n: int, arms: int, turns: float, noise: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """arms interleaved spirals, each turning `turns` times, starting away from the centre where they would crowd"""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % arms
    t = np.sqrt(rng.uniform(0.15, 1.0, n)) * 2 * np.pi * turns     # sqrt: uniform density along the arm
    angle = t + 2 * np.pi * y / arms
    x = np.stack([t * np.cos(angle), t * np.sin(angle)], 1) / (2 * np.pi * turns)
    return x + noise * rng.standard_normal(x.shape), y


def make_dataset(cfg: DataConfig) -> tuple[np.ndarray, np.ndarray]:
    """(x, labels), x as float32 of shape (n, 2)"""
    noise = NOISE[cfg.name] if cfg.noise is None else cfg.noise
    if cfg.name == "moons":
        x, y = datasets.make_moons(cfg.n, noise=noise, random_state=cfg.seed)
    else:
        x, y = spirals(cfg.n, cfg.arms, cfg.turns, noise, cfg.seed)
    return x.astype(np.float32), y.astype(np.int32)
