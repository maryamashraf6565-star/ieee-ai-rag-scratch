"""Cosine similarity on numpy vectors.

cos(a, b) = (a . b) / (|a| * |b|)
"""

import numpy as np


def cosine_similarity(query_vector, matrix):
    """Score one vector against every row of a matrix.

    query_vector: shape (d,)   e.g. the embedded question
    matrix:       shape (n, d) e.g. the embedded chunks
    returns:      shape (n,)   one score per row, from -1 to 1
    """
    query_vector = np.asarray(query_vector, dtype=float)
    matrix = np.asarray(matrix, dtype=float)

    dot_products = matrix @ query_vector
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
    norms[norms == 0] = 1e-12  # avoid dividing by zero for empty vectors
    return dot_products / norms


def top_k(query_vector, matrix, k=3):
    """Return [(row_index, score), ...] for the k most similar rows, best first."""
    scores = cosine_similarity(query_vector, matrix)
    best = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in best]
