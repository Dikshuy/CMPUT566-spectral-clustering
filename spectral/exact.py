import numpy as np
import scipy.optimize
import scipy.sparse as sp
import scipy.sparse.linalg

from spectral.graph import Graph


def exact_eigs(graph: Graph, d: int) -> tuple[np.ndarray, np.ndarray]:
    """the d smallest eigenpairs of L_rw = D^-1 L, i.e. L v = lambda D v with V^T D V = I"""
    s = 1.0 / np.sqrt(graph.degree)
    L_sym = sp.diags(s) @ graph.laplacian() @ sp.diags(s)
    n_comp, comp = sp.csgraph.connected_components(graph.W, directed=False)
    Z = np.zeros((graph.n, n_comp))
    Z[np.arange(graph.n), comp] = 1.0 / s
    Z /= np.linalg.norm(Z, axis=0)
    if n_comp >= d:
        return np.zeros(d), s[:, None] * Z[:, :d]
    proj = lambda v: v - Z @ (Z.T @ v)
    op = scipy.sparse.linalg.LinearOperator((graph.n, graph.n), dtype=np.float64, matvec=lambda v: proj(2.0 * v - L_sym @ proj(v)))
    mu, Y = scipy.sparse.linalg.eigsh(op, k=d - n_comp, which="LA", tol=1e-10, v0=proj(np.ones(graph.n)))
    order = np.argsort(-mu)
    lam = np.concatenate([np.zeros(n_comp), 2.0 - mu[order]])
    return lam, s[:, None] * np.concatenate([Z, Y[:, order]], axis=1)


def extend(Wq: sp.csr_matrix, V: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """Nystrom extension to new points: row x of L v = lambda D v solved for v(x), given v on the graph"""
    d = np.asarray(Wq.sum(1)).ravel()
    return (Wq @ V) / (d[:, None] * (1.0 - lam[None, :]))


def subspace(U: np.ndarray, V: np.ndarray, degree: np.ndarray) -> float:
    """overlap ||Q_V^T Q_U||_F^2 / d in [0, 1] of the spans of U and V, in the D-inner product"""
    s = np.sqrt(degree)[:, None]
    return np.linalg.norm(np.linalg.qr(s * V)[0].T @ np.linalg.qr(s * U)[0]) ** 2 / U.shape[1]


def compare(U: np.ndarray, V: np.ndarray, lam_hat: np.ndarray, lam: np.ndarray, graph: Graph) -> dict:
    """compare learned (U, lam_hat) against exact (V, lam), in the D-inner product <a, b> = a^T D b"""
    degree = graph.degree
    s = np.sqrt(degree)[:, None]
    Us, Vs = s * U, s * V
    C = np.abs((Us / np.linalg.norm(Us, axis=0)).T @ (Vs / np.linalg.norm(Vs, axis=0)))
    _, match = scipy.optimize.linear_sum_assignment(C, maximize=True)
    rayleigh = (U * (graph.laplacian() @ U)).sum(0) / (Us * Us).sum(0)
    return {
        "cosine": np.diag(C),
        "cosine_matched": C[np.arange(len(C)), match],
        "match": match,
        "subspace": subspace(U, V, degree),
        "eig_abs_err": np.abs(lam_hat - lam),
        "rayleigh": rayleigh,
        "rayleigh_abs_err": np.abs(rayleigh - lam),
        "orth_err": np.linalg.norm(Us.T @ Us / degree.sum() - np.eye(U.shape[1])),
    }
