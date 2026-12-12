from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class DataConfig:
    """synthetic: moons, circles (2 clusters), spirals (arms clusters); real: coil20 (20), fmnist (10), mnist (10)"""
    name: Literal["moons", "circles", "spirals", "coil20", "fmnist", "mnist"] = "moons"
    n: int | None = None            # None: 2000 synthetic points, or the whole real dataset
    noise: float | None = None      # None: 0.1 for moons, 0.05 for circles, 0.06 for spirals
    arms: int = 3                   # spirals only
    turns: float = 0.75             # spirals only
    test_frac: float = 0.2          # held out of the graph and training, for out-of-sample evaluation
    seed: int = 0


@dataclass(frozen=True)
class GraphConfig:
    """kNN graph with Gaussian weights"""
    k: int = 10


@dataclass(frozen=True)
class NetConfig:
    """MLP: Linear + tanh -> (Linear + relu)^{hid_layers - 1} -> Linear"""
    hid_dim: int = 256
    hid_layers: int = 3


@dataclass(frozen=True)
class ALLOConfig:
    """ALLO: eigenvectors of L_rw with learned duals and barrier"""
    d: int = 8
    net: NetConfig = NetConfig()
    graph_coef: float = 1.0
    lr: float = 1e-3
    lr_final: float = 1e-5
    barrier_init: float = 0.5
    barrier_min: float = 0.0
    barrier_max: float = 5.0
    duals_init: float = -1.0
    duals_min: float = -100.0
    duals_max: float = 100.0
    duals_step_size: float = 1.0


@dataclass(frozen=True)
class RunConfig:
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
    steps: int = 10_000
    batch_size: int = 1024
    log_every: int = 1000
    out_dir: str = "runs"
    name: str = ""


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    allo: ALLOConfig = field(default_factory=ALLOConfig)
    run: RunConfig = field(default_factory=RunConfig)
