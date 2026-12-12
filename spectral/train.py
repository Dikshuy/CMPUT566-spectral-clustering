import json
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
from spectral.exact import compare, exact_eigs, extend, subspace
from spectral.graph import Graph, extension_weights, knn_graph


# === sampling ===

class GraphData(NamedTuple):
    x: jax.Array        # (n, dim) features
    src: jax.Array      # (E,) ordered edges
    dst: jax.Array
    p_edge: jax.Array   # (E,) W_ij / vol
    p_node: jax.Array   # (n,) d_i / vol: sampling the constraint by degree makes ALLO learn L_rw


def graph_data(x: np.ndarray, graph: Graph) -> GraphData:
    src, dst, w = graph.edges()
    return GraphData(jnp.asarray(x), jnp.asarray(src), jnp.asarray(dst), jnp.asarray(w / w.sum(), jnp.float32),
                     jnp.asarray(graph.degree / graph.vol, jnp.float32))


def sample_batch(data: GraphData, key: jax.Array, batch_size: int) -> Batch:
    """edges proportional to W_ij; constraint points proportional to their degree"""
    k_edge, k1, k2 = jax.random.split(key, 3)
    e = jax.random.choice(k_edge, data.src.shape[0], (batch_size,), p=data.p_edge)
    c1, c2 = (jax.random.choice(k, data.x.shape[0], (batch_size,), p=data.p_node) for k in (k1, k2))
    return Batch(data.x[data.src[e]], data.x[data.dst[e]], data.x[c1], data.x[c2])


def make_chunk_fn(graphdef, batch_size: int, length: int):
    """jit(vmap over seeds) of `length` steps; returns the new state and per-seed mean metrics"""
    def seed_chunk(state, data, key, start):
        def body(state, step):
            model = nnx.merge(graphdef, state)
            metrics = model.update(sample_batch(data, jax.random.fold_in(key, step), batch_size))
            return nnx.state(model), metrics

        state, metrics = jax.lax.scan(body, state, start + jnp.arange(length))
        return state, jax.tree.map(lambda m: m.mean(0), metrics)

    return jax.jit(jax.vmap(seed_chunk, in_axes=(0, None, 0, None)), donate_argnums=0)


# === learners ===

def build_learner(cfg: Config, x_dim: int, mean, std, key) -> Learner:
    return Learner(cfg.allo, x_dim, mean, std, cfg.run.steps, nnx.Rngs(key))


def abstract_learner(cfg: Config, x_dim: int):
    zeros = jnp.zeros(x_dim)
    return nnx.split(nnx.eval_shape(lambda: build_learner(cfg, x_dim, zeros, zeros, jax.random.key(0))))


def init_learners(cfg: Config, x: np.ndarray, keys: jax.Array):
    std = x.std(0)
    std = np.maximum(std, 0.1 * std.mean())
    return jax.jit(jax.vmap(lambda k: nnx.split(build_learner(cfg, x.shape[1], x.mean(0), std, k))[1]))(keys)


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


# === run() ===

class Setup(NamedTuple):
    x_all: np.ndarray
    y_all: np.ndarray
    tr: np.ndarray          # training indices
    te: np.ndarray          # held-out indices
    graph: Graph            # kNN graph of the training points
    lam: np.ndarray         # exact eigenvalues of L_rw
    V: np.ndarray           # exact eigenvectors, (n_train, d)
    times: dict


def split(n: int, test_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """sorted (train, test) indices"""
    perm = np.random.default_rng(seed).permutation(n)
    n_test = int(round(test_frac * n))
    return np.sort(perm[n_test:]), np.sort(perm[:n_test])


def setup(cfg: Config) -> Setup:
    x_all, y_all = make_dataset(cfg.data)
    tr, te = split(len(x_all), cfg.data.test_frac, cfg.data.seed)
    assert len(te) > 0, "data.test_frac must hold out at least one point"
    x = x_all[tr]

    t = time.perf_counter()
    graph = knn_graph(x, cfg.graph)
    t_knn = time.perf_counter() - t
    t = time.perf_counter()
    lam, V = exact_eigs(graph, cfg.allo.d)
    times = {"knn": t_knn, "exact": time.perf_counter() - t}

    print(f"[graph] n={graph.n} (test {len(te)}) dim={x.shape[1]} edges={graph.W.nnz} "
          f"components={graph.n_components()}  knn {times['knn']:.1f}s  eigsh {times['exact']:.1f}s")
    print(f"[exact] lambda = {np.array2string(lam, precision=4)}")
    return Setup(x_all, y_all, tr, te, graph, lam, V, times)


def train(cfg: Config, s: Setup):
    """ALLO for cfg.run.steps steps"""
    x = s.x_all[s.tr]
    data = graph_data(x, s.graph)
    keys = jnp.stack([jax.random.key(seed) for seed in cfg.run.seeds])
    graphdef, _ = abstract_learner(cfg, x.shape[1])
    state = init_learners(cfg, x, keys)
    chunk = make_chunk_fn(graphdef, cfg.run.batch_size, cfg.run.log_every)

    history, t_train = [], 0.0
    print(f"{'step':>7} {'graph':>8} {'orth':>7} {'subspace':>8} {'cos':>6} {'eig_err':>8} {'time':>6}")
    for start in range(0, cfg.run.steps, cfg.run.log_every):
        t = time.perf_counter()
        state, metrics = chunk(state, data, keys, jnp.int32(start))
        jax.block_until_ready(state)
        t_train += time.perf_counter() - t

        U, mu_hat = embed(graphdef, state, x)
        lam_hat = mu_hat / cfg.allo.graph_coef      # the duals learn c * lambda
        evals = [compare(U[i], s.V, lam_hat[i], s.lam, s.graph) for i in range(len(cfg.run.seeds))]
        row = {"step": start + cfg.run.log_every, "time": t_train, **{k: float(v.mean()) for k, v in metrics.items()},
               **{k: np.mean([e[k] for e in evals], 0) for k in evals[0] if k != "match"}}
        history.append(row)
        print(f"{row['step']:>7} {row['graph_loss']:>8.4f} {row['orth_err']:>7.4f} {row['subspace']:>8.4f} "
              f"{row['cosine'].mean():>6.3f} {row['eig_abs_err'].mean():>8.2e} {t_train:>5.0f}s")
    return graphdef, state, history, t_train


def held_out(cfg: Config, s: Setup, methods: dict) -> tuple[dict, dict]:
    """subspace overlap per method on training points (vs V) and held-out points (vs the full graph's eigenvectors)"""
    graph_all = knn_graph(s.x_all, cfg.graph)
    _, V_all = exact_eigs(graph_all, cfg.allo.d)
    train_sub = {name: subspace(Z, s.V, s.graph.degree) for name, (Z, _) in methods.items()}
    test_sub = {name: subspace(Zt, V_all[s.te], graph_all.degree[s.te]) for name, (_, Zt) in methods.items()}
    print("[subspace] " + "  ".join(f"{n}: train {train_sub[n]:.4f} test {test_sub[n]:.4f}" for n in methods))
    return train_sub, test_sub


def cluster(s: Setup, methods: dict) -> tuple[int, list, dict]:
    """k-means fitted on training points; held-out points go to the nearest centre"""
    x, y, xt, yt = s.x_all[s.tr], s.y_all[s.tr], s.x_all[s.te], s.y_all[s.te]
    k = len(np.unique(s.y_all))
    embeddings = {"kmeans": (x, xt), **{n: (Z[:, :k], Zt[:, :k]) for n, (Z, Zt) in methods.items()}}
    fmt = lambda d: "/".join(f"{d[m]:.3f}" for m in ("acc", "nmi", "ari"))
    print(f"[cluster] k={k}   {'train acc/nmi/ari':>20}   {'test acc/nmi/ari':>20}")
    results, labels = [], {}
    for name, (z, zt) in embeddings.items():
        km = kmeans(z, k)
        sc, sct = scores(y, km.labels_), scores(yt, km.predict(zt))
        results.append({"method": name, "train": sc, "test": sct})
        labels[name] = km.labels_
        print(f"[cluster] {name:<8} {fmt(sc):>20}   {fmt(sct):>20}")
    return k, results, labels


def run(cfg: Config) -> dict:
    s = setup(cfg)
    graphdef, state, history, s.times["allo"] = train(cfg, s)
    run_dir = Path(cfg.run.out_dir) / (cfg.run.name or time.strftime("%Y%m%d-%H%M%S"))
    checkpoint.save(run_dir, cfg, s.x_all.shape[1], state, history)

    # (training, held-out) eigenvectors per method; exact ones reach held-out points by Nystrom
    x, xt = s.x_all[s.tr], s.x_all[s.te]
    U, mu_hat = embed(graphdef, state, x)
    Ut, _ = embed(graphdef, state, xt)
    Vt = extend(extension_weights(s.graph, x, xt, cfg.graph.k), s.V, s.lam)
    methods = {"exact": (s.V, Vt), **{f"allo{seed}": (U[i], Ut[i]) for i, seed in enumerate(cfg.run.seeds)}}

    train_sub, test_sub = held_out(cfg, s, methods)
    k, clustering, labels = cluster(s, methods)

    lam_hat = mu_hat / cfg.allo.graph_coef
    summary = {"n_train": len(s.tr), "n_test": len(s.te), "dim": int(x.shape[1]), "k": k,
               "components": int(s.graph.n_components()), "times": s.times, "lam": s.lam.tolist(),
               "lam_hat": lam_hat.tolist(), "train_subspace": train_sub, "test_subspace": test_sub,
               "clustering": clustering, "final": {key: np.asarray(v).tolist() for key, v in history[-1].items()}}
    (run_dir / "results.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"[saved] {run_dir}")
    return {"run_dir": run_dir, "x": x, "y": s.y_all[s.tr], "U": U, "lam_hat": lam_hat, "V": s.V, "lam": s.lam,
            "history": history, "clusters": labels}
