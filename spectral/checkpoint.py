import pickle
from pathlib import Path

import jax
from flax import nnx

from spectral.config import Config

FILE = "allo.pkl"


def save(run_dir: Path, cfg: Config, x_dim: int, state, history: list) -> Path:
    """the learners' state (stacked over seeds) as plain arrays, with what is needed to rebuild them"""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / FILE
    with open(path, "wb") as f:
        pickle.dump({"config": cfg, "x_dim": x_dim, "state": nnx.to_pure_dict(jax.device_get(state)), "history": history}, f)
    return path


def load(run_dir: Path):
    """(cfg, graphdef, state, history): the learners rebuilt from the config, with the saved state put back"""
    from spectral.train import abstract_learner

    with open(Path(run_dir) / FILE, "rb") as f:
        ckpt = pickle.load(f)
    graphdef, state = abstract_learner(ckpt["config"], ckpt["x_dim"])
    nnx.replace_by_pure_dict(state, ckpt["state"])
    return ckpt["config"], graphdef, state, ckpt["history"]
