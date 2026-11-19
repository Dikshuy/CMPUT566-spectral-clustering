import time
from functools import partial
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from spectral import checkpoint
from spectral.allo import Batch, Learner
from spectral.cluster import kmeans, scores
from spectral.config import Config
from spectral.data import make_dataset
from spectral.exact import compare, exact_eigs
from spectral.graph import knn_graph


class GraphData(NamedTuple):
    x: jax.Array        # (n, dim) features
    src: jax.Array      # (E,) ordered edges
    dst: jax.Array
    p_edge: jax.Array   # (E,) W_ij / vol


def sample_batch(data: GraphData, key: jax.Array, batch_size: int) -> Batch:
    """edges proportional to W_ij; constraint points uniformly"""
    k_edge, k1, k2 = jax.random.split(key, 3)
    e = jax.random.choice(k_edge, data.src.shape[0], (batch_size,), p=data.p_edge)
    c1, c2 = (jax.random.randint(k, (batch_size,), 0, data.x.shape[0]) for k in (k1, k2))
    return Batch(data.x[data.src[e]], data.x[data.dst[e]], data.x[c1], data.x[c2])


def make_chunk_fn(graphdef, batch_size: int, length: int):
    """jit(vmap over seeds); returns the new state and per-seed mean metrics"""
    def seed_chunk(state, data, key, start):
        def body(state, step):
            model = nnx.merge(graphdef, state)
            metrics = model.update(sample_batch(data, jax.random.fold_in(key, step), batch_size))
            return nnx.state(model), metrics

        state, metrics = jax.lax.scan(body, state, start + jnp.arange(length))
        return state, jax.tree.map(lambda m: m.mean(0), metrics)

    return jax.jit(jax.vmap(seed_chunk, in_axes=(0, None, 0, None)), donate_argnums=0)


def build_learner(cfg: Config, x_dim: int, mean, std, key) -> Learner:
    return Learner(cfg.allo, x_dim, mean, std, cfg.run.steps, nnx.Rngs(key))


def abstract_learner(cfg: Config, x_dim: int):
    """(graphdef, state) of a learner, without allocating its arrays"""
    zeros = jnp.zeros(x_dim)
    return nnx.split(nnx.eval_shape(lambda: build_learner(cfg, x_dim, zeros, zeros, jax.random.key(0))))


@partial(jax.jit, static_argnums=0)
def _embed(graphdef, state, x):
    def one_seed(s):
        model = nnx.merge(graphdef, s)
        return model.allo(x), model.allo.eigenvalues()
    return jax.vmap(one_seed)(state)


def embed(graphdef, state, x) -> tuple[np.ndarray, np.ndarray]:
    """(U, mu_hat) of the points x, per seed: (seeds, n, d) and (seeds, d)"""
    U, mu_hat = _embed(graphdef, state, jnp.asarray(x))
    return np.asarray(U), np.asarray(mu_hat)


def run(cfg: Config) -> dict:
    x, y = make_dataset(cfg.data)
    graph = knn_graph(x, cfg.graph)
    lam, V = exact_eigs(graph, cfg.allo.d)
    print(f"[graph] n={graph.n} edges={graph.W.nnz} components={graph.n_components()}")
    print(f"[exact] lambda = {np.array2string(lam, precision=4)}")

    src, dst, w = graph.edges()
    data = GraphData(jnp.asarray(x), jnp.asarray(src), jnp.asarray(dst), jnp.asarray(w / w.sum(), jnp.float32))

    graphdef, _ = abstract_learner(cfg, x.shape[1])
    keys = jnp.stack([jax.random.key(s) for s in cfg.run.seeds])
    state = jax.jit(jax.vmap(lambda k: nnx.split(build_learner(cfg, x.shape[1], x.mean(0), x.std(0), k))[1]))(keys)
    chunk = make_chunk_fn(graphdef, cfg.run.batch_size, cfg.run.log_every)

    L = graph.laplacian()
    history, t = [], time.perf_counter()
    print(f"{'step':>7} {'graph':>8} {'orth':>7} {'barrier':>7} {'cos':>6} {'cos_mat':>7} {'subspace':>8} {'eig_err':>8} {'ray_err':>8} {'time':>6}")
    for start in range(0, cfg.run.steps, cfg.run.log_every):
        state, metrics = chunk(state, data, keys, jnp.int32(start))
        U, mu_hat = embed(graphdef, state, x)
        lam_hat = mu_hat * graph.vol / graph.n      # ALLO's duals learn mu = lambda * n / vol
        evals = [compare(U[s], V, lam_hat[s], lam, L) for s in range(len(cfg.run.seeds))]
        row = {"step": start + cfg.run.log_every, **{k: float(v.mean()) for k, v in metrics.items()},
               **{k: np.mean([e[k] for e in evals], 0) for k in evals[0] if k != "match"}}
        history.append(row)
        print(f"{row['step']:>7} {row['graph_loss']:>8.4f} {row['orth_err']:>7.4f} {row['barrier']:>7.3f} "
              f"{row['cosine'].mean():>6.3f} {row['cosine_matched'].mean():>7.3f} {row['subspace']:>8.4f} "
              f"{row['eig_abs_err'].mean():>8.2e} {row['rayleigh_abs_err'].mean():>8.2e} {time.perf_counter() - t:>5.0f}s")

    run_dir = Path(cfg.run.out_dir) / (cfg.run.name or time.strftime("%Y%m%d-%H%M%S"))
    print(f"[saved] {checkpoint.save(run_dir, cfg, x.shape[1], state, history)}")

    print(f"[final] cosine         (mean over seeds) = {np.array2string(history[-1]['cosine'], precision=3)}")
    print(f"[final] cosine_matched (mean over seeds) = {np.array2string(history[-1]['cosine_matched'], precision=3)}")
    for s, e in zip(cfg.run.seeds, evals):
        print(f"[final] seed {s}: learned i -> exact {e['match'].tolist()}")
    print(f"[final] lambda     (exact)  = {np.array2string(lam, precision=4)}")
    print(f"[final] lambda_hat (duals)  = {np.array2string(lam_hat[0], precision=4)}  (seed 0)")
    print(f"[final] rayleigh   (U)      = {np.array2string(evals[0]['rayleigh'], precision=4)}  (seed 0)")

    # k-means on the first k eigenvectors, against k-means on the raw data
    k = len(np.unique(y))
    embeddings = {"kmeans (raw x)": x, "spectral (exact)": V[:, :k],
                  **{f"spectral (ALLO, seed {s})": U[i, :, :k] for i, s in enumerate(cfg.run.seeds)}}
    print(f"[cluster] k={k}")
    clusters = {}
    for name, z in embeddings.items():
        clusters[name] = kmeans(z, k)
        sc = scores(y, clusters[name])
        print(f"[cluster] {name:<26} acc={sc['acc']:.3f}  nmi={sc['nmi']:.3f}  ari={sc['ari']:.3f}")
    return {"run_dir": run_dir, "x": x, "y": y, "U": U, "lam_hat": lam_hat, "V": V, "lam": lam, "history": history,
            "clusters": clusters}
