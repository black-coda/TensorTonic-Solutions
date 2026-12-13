import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity between two vectors as a Python float.
    """
    vec_a = np.asarray(a, dtype=np.float64)
    vec_b = np.asarray(b, dtype=np.float64)

    if vec_a.shape != vec_b.shape:
        raise ValueError(f"Shape mismatch: {vec_a.shape} vs {vec_b.shape}")

    den = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    if den == 0.0:
        return 0.0

    return float(np.dot(vec_a, vec_b) / den)