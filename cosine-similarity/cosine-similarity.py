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
    return np.sqrt(np.sum(np.pow(np.asarray(params), 2)))

def dot_product(a: list, b: list) -> float:
    return np.asarray(a) @ np.asarray(b)