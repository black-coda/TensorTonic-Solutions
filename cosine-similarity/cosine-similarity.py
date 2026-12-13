import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    den = (euclidean_norm(a) * euclidean_norm(b))
    if den <= 0:
        den += 1e9
    return dot_product(a, b) / den

def euclidean_norm(params: list) -> float:
    params = np.asarray(params)
    return np.sqrt(np.sum(np.pow(params, 2)))

def dot_product(a: list, b: list) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return a @ b       