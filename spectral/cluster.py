import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, confusion_matrix, normalized_mutual_info_score


def kmeans(z: np.ndarray, k: int, seed: int = 0) -> KMeans:
    """k-means fitted to the rows of z (labels_; predict for new rows)"""
    return KMeans(k, n_init=10, random_state=seed).fit(z)


def hungarian_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """accuracy under the one-to-one cluster -> class mapping that maximises it"""
    C = confusion_matrix(y, pred)
    rows, cols = linear_sum_assignment(C, maximize=True)
    return C[rows, cols].sum() / len(y)


def scores(y: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "acc": hungarian_accuracy(y, pred),
        "nmi": normalized_mutual_info_score(y, pred),
        "ari": adjusted_rand_score(y, pred),
    }
