import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors

from spectral.config import GraphConfig


@dataclass(frozen=True)
class Graph:
    """weighted undirected graph: W symmetric with zero diagonal; sigma the per-point kernel bandwidths"""
    W: sp.csr_matrix
    sigma: np.ndarray

    @property
    def n(self) -> int:
        return self.W.shape[0]

    @property
    def degree(self) -> np.ndarray:
        return np.asarray(self.W.sum(1)).ravel()

    @property
    def vol(self) -> float:
        return float(self.W.sum())

    def laplacian(self) -> sp.csr_matrix:
        """L = D - W"""
        return (sp.diags(self.degree) - self.W).tocsr()

    def edges(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ordered pairs (i, j) with W_ij > 0 and their weights; both directions of each edge appear"""
        coo = self.W.tocoo()
        return coo.row.astype(np.int32), coo.col.astype(np.int32), coo.data

    def n_components(self) -> int:
        return connected_components(self.W, directed=False)[0]


def _kernel(dist: np.ndarray, idx: np.ndarray, sigma_ref: np.ndarray | None, n_ref: int) -> sp.csr_matrix:
    """rows exp(-d^2 / (sigma_q sigma_j)) over each query's neighbours j, sigma_q the distance to its k-th neighbour"""
    sigma = np.maximum(dist[:, -1], 1e-12)
    sigma_ref = sigma if sigma_ref is None else sigma_ref
    w = np.exp(-dist**2 / (sigma[:, None] * sigma_ref[idx]))
    k = idx.shape[1]
    return sp.csr_matrix((w.ravel(), (np.repeat(np.arange(len(idx)), k), idx.ravel())), shape=(len(idx), n_ref))


def knn_graph(x: np.ndarray, cfg: GraphConfig) -> Graph:
    """kNN graph with W_ij = exp(-|x_i - x_j|^2 / (sigma_i sigma_j)), sigma_i the distance to i's k-th neighbour"""
    n = len(x)

    # connect each point to its k nearest neighbours (dropping itself) and compute weights
    dist, idx = NearestNeighbors(n_neighbors=cfg.k + 1).fit(x).kneighbors(x)
    A = _kernel(dist[:, 1:], idx[:, 1:], None, n)

    # symmetrize and remove self-loops
    W = A.maximum(A.T)
    W.setdiag(0)
    W.eliminate_zeros()
    graph = Graph(W.tocsr(), np.maximum(dist[:, -1], 1e-12))

    if (c := graph.n_components()) > 1:
        warnings.warn(f"kNN graph has {c} connected components: the eigenvalue 0 has multiplicity {c}")
    return graph


def extension_weights(graph: Graph, x: np.ndarray, x_new: np.ndarray, k: int) -> sp.csr_matrix:
    """(n_new, n) kernel weights from new points to their k nearest graph points x, with the graph's bandwidths"""
    dist, idx = NearestNeighbors(n_neighbors=k).fit(x).kneighbors(x_new)
    return _kernel(dist, idx, graph.sigma, len(x))
